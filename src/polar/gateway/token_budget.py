"""Conservative per-session token accounting for root and child requests."""

import asyncio
import hashlib
import json
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import fcntl


class BudgetError(RuntimeError):
    pass


class BudgetContended(BudgetError):
    pass


class SessionTokenBudget:
    """Persist one hard token budget for every request in a rollout session.

    The gateway does not have a certified input-token count before it sends a
    request. Each reservation therefore includes the complete input bound and
    the requested output bound. The bound is released only after the response
    reports valid prompt, cache, and completion usage.
    """

    lock_timeout_seconds = 5.0
    contention_timeout_seconds = 360.0

    def __init__(self, root, limit=None, input_bound=65536):
        self.interrupt_actual = os.environ.get("POLAR_TOKEN_BUDGET_MODE") == "interrupt_actual"
        if limit is None:
            limit = int(os.environ.get("POLAR_SESSION_TOKEN_LIMIT", "262144"))
        input_bound = int(os.environ.get("POLAR_REQUEST_INPUT_BOUND", str(input_bound)))
        candidate = Path(root)
        self.root = candidate.resolve()
        run_root = Path("/rl-storage/warnold-dynamo/runs")
        if not candidate.is_absolute() or run_root not in self.root.parents:
            raise ValueError("token budget evidence root must be run-scoped")
        if (limit not in (262144, 524288)
                or input_bound not in (65536, 131072, 262144)
                or (not self.interrupt_actual and limit != 262144)):
            raise ValueError("unsupported token budget contract")
        self.root.mkdir(parents=True, exist_ok=True)
        self.limit, self.input_bound = limit, input_bound
        self.sessions = {}

    def _path(self, sid):
        return self.root / (hashlib.sha256(sid.encode()).hexdigest() + ".json")

    def _lock_path(self, sid):
        return self._path(sid).with_suffix(".lock")

    @contextmanager
    def _locked(self, sid):
        # Only requests for one rollout session touch the same ledger file.
        # A per-session lock avoids making unrelated gateways wait on one
        # global NFS advisory lock while retaining cross-process atomicity for
        # the agent/grader pair.
        with self._lock_path(sid).open("a+") as lock:
            deadline = time.monotonic() + self.lock_timeout_seconds
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise BudgetError("token_budget_lock_timeout")
                    time.sleep(0.01)
            yield

    def _load_saved(self, sid):
        path = self._path(sid)
        if not path.exists():
            return None
        try:
            state = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            raise BudgetError("token_budget_evidence_corrupt") from exc
        if not isinstance(state, dict) or state.get("session_id") != sid:
            raise BudgetError("token_budget_evidence_corrupt")
        if state.get("limit") not in (None, self.limit):
            raise BudgetError("token_budget_evidence_corrupt")
        for field in ("used", "reserved", "requests"):
            if type(state.get(field)) is not int or state[field] < 0:
                raise BudgetError("token_budget_evidence_corrupt")
        reservations = state.get("reservations")
        if reservations is not None and (
            not isinstance(reservations, list)
            or any(type(value) is not int or value <= 0 for value in reservations)
            or sum(reservations) != state["reserved"]
        ):
            raise BudgetError("token_budget_evidence_corrupt")
        return state

    def _state_for_update(self, sid):
        saved = self._load_saved(sid)
        if saved is not None:
            return saved
        return self.sessions.get(sid)

    def _save_unlocked(self, sid, state):
        target = self._path(sid)
        tmp = target.with_suffix(".tmp")
        record = dict(
            state,
            session_id=sid,
            limit=self.limit,
            unused=max(self.limit - state["used"], 0),
            available=max(self.limit - state["used"] - (0 if getattr(self, "interrupt_actual", False) else state["reserved"]), 0),
            mode="interrupt_actual" if getattr(self, "interrupt_actual", False) else "reservation",
        )
        with tmp.open("w") as stream:
            json.dump(record, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, target)
        directory_fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

    def _save(self, sid, state):
        with self._locked(sid):
            self._save_unlocked(sid, state)

    def _wake_waiters(self, sid):
        # settle/fail/finish can run in a worker thread. Wake the owning
        # event loop through its thread-safe callback API.
        waiters_lock = getattr(self, "_waiters_lock", None)
        if waiters_lock is None:
            entries = ()
        else:
            with waiters_lock:
                entries = tuple(getattr(self, "_waiters", {}).get(sid, ()))
        for loop, waiter in entries:
            try:
                loop.call_soon_threadsafe(waiter.set)
            except RuntimeError:
                # The waiter loop can already be closed during shutdown.
                pass

    @staticmethod
    def _validate_session_id(sid):
        if not isinstance(sid, str) or not sid:
            raise BudgetError("token_budget_missing_session")

    def reserve(self, sid, request):
        self._validate_session_id(sid)
        if not isinstance(request, dict):
            raise BudgetError("token_budget_invalid_request")
        if request.get("n", 1) != 1:
            raise BudgetError("token_budget_requires_single_choice")
        output = request.get("max_tokens")
        max_output = int(os.environ.get("POLAR_MAX_REQUEST_OUTPUT_TOKENS", "8192"))
        if type(output) is not int or not 0 < output <= max_output:
            raise BudgetError(
                f"token_budget_requires_max_tokens_1_to_{max_output}"
            )
        amount = self.input_bound + output
        with self._locked(sid):
            state = self._state_for_update(sid)
            if state is None:
                state = dict(
                    used=0,
                    reserved=0,
                    reservations=[],
                    requests=0,
                    status="active",
                )
            elif state.get("status") == "unknown_usage_fail_closed":
                # Keep the terminal reason visible to callers. The session
                # cannot be reopened after usage evidence is missing.
                raise BudgetError("token_budget_unknown_usage_fail_closed")
            elif state.get("terminal"):
                raise BudgetError("token_budget_session_already_recorded")
            elif state.get("status") != "active":
                raise BudgetError("token_budget_" + str(state.get("status")))
            elif "reservations" not in state and state["reserved"]:
                raise BudgetError("token_budget_legacy_reservation")
            else:
                state.setdefault("reservations", [])
            if getattr(self, "interrupt_actual", False) and state["used"] >= self.limit:
                state["status"] = "exhausted"
                self.sessions[sid] = state
                self._save_unlocked(sid, state)
                raise BudgetError("token_budget_exhausted")
            if not getattr(self, "interrupt_actual", False) and state["used"] + state["reserved"] + amount > self.limit:
                if state["reserved"] > 0 and state["used"] + amount <= self.limit:
                    # Other requests hold the available budget. Wait for one
                    # of them to settle instead of stopping the session.
                    raise BudgetContended("token_budget_temporary_contention")
                state["status"] = "reservation_blocked"
                self.sessions[sid] = state
                self._save_unlocked(sid, state)
                raise BudgetError(
                    "token_budget_reservation_blocked_unused_"
                    + str(self.limit - state["used"])
                )
            state.setdefault("reservations", []).append(amount)
            state["reserved"] += amount
            state["requests"] += 1
            self.sessions[sid] = state
            self._save_unlocked(sid, state)
        return amount

    async def reserve_async(self, sid, request):
        if not hasattr(self, "_waiters"):
            self._waiters = {}
        if not hasattr(self, "_waiters_lock"):
            self._waiters_lock = threading.Lock()
        deadline = time.monotonic() + self.contention_timeout_seconds
        while True:
            try:
                return await self._reserve_off_thread(sid, request)
            except BudgetContended:
                if time.monotonic() >= deadline:
                    # Preserve outstanding reservations. An orphan or slow
                    # request must not grant a replacement budget.
                    raise BudgetError("token_budget_contention_timeout")
                waiter = asyncio.Event()
                loop = asyncio.get_running_loop()
                with self._waiters_lock:
                    waiters = self._waiters.setdefault(sid, set())
                    waiters.add((loop, waiter))
                # Registration has no await. Cancellation owns no reservation
                # and changes no counters.
                try:
                    await asyncio.wait_for(waiter.wait(), timeout=0.5)
                except asyncio.TimeoutError:
                    # Another gateway process can settle the request without
                    # access to this process's in-memory waiter set.
                    pass
                finally:
                    with self._waiters_lock:
                        waiters.discard((loop, waiter))
                        if not waiters:
                            self._waiters.pop(sid, None)

    async def _transaction(self, operation, *args):
        # Bound storage work submitted by one gateway. A hard-mounted NFS
        # outage can stall a syscall even with nonblocking flock; it must not
        # create an unbounded queue of threads or stall the event loop.
        if not hasattr(self, "_io_slots"):
            self._io_slots = asyncio.Semaphore(8)
        try:
            await asyncio.wait_for(self._io_slots.acquire(), timeout=5.0)
        except asyncio.TimeoutError as exc:
            raise BudgetError("token_budget_storage_queue_timeout") from exc
        try:
            return await asyncio.to_thread(operation, *args)
        finally:
            self._io_slots.release()

    async def _run_off_thread(self, operation, *args):
        """Run one complete ledger transaction outside the event loop.

        The NFS flock and fsync are both synchronous. Shielding the worker
        lets cancellation wait for a transaction that already started, so a
        settled usage record cannot be left half-written.
        """
        task = asyncio.create_task(self._transaction(operation, *args))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError as cancellation:
            try:
                await self._wait_for_task(task)
            except BaseException as operation_error:
                raise cancellation from operation_error
            raise cancellation
    @staticmethod
    async def _wait_for_task(task):
        """Wait for a shielded worker even if cancellation is repeated."""
        while True:
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                if task.cancelled():
                    raise
                continue
    async def _reserve_off_thread(self, sid, request):
        task = asyncio.create_task(self._transaction(self.reserve, sid, request))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError as cancellation:
            # If reserve won the race with cancellation, no upstream call was
            # made by this coroutine. Release that exact escrow atomically.
            try:
                amount = await self._wait_for_task(task)
            except BaseException as operation_error:
                raise cancellation from operation_error
            try:
                await self._run_off_thread(self._release_reservation, sid, amount)
            except BaseException as release_error:
                raise cancellation from release_error
            raise cancellation
    async def settle_async(self, sid, amount, response):
        return await self._run_off_thread(self.settle, sid, amount, response)
    async def fail_async(self, sid):
        return await self._run_off_thread(self.fail, sid)
    async def finish_async(self, sid):
        return await self._run_off_thread(self.finish, sid)
    def _release_reservation(self, sid, amount):
        """Release an escrow created by a cancelled, not-yet-sent request."""
        self._validate_session_id(sid)
        with self._locked(sid):
            state = self._state_for_update(sid)
            if state is None or state.get("terminal"):
                return
            reservations = state.get("reservations")
            if not isinstance(reservations, list) or amount not in reservations:
                return
            if type(state.get("reserved")) is not int or state["reserved"] < amount:
                raise BudgetError("token_budget_reservation_corrupt")
            reservations.remove(amount)
            state["reserved"] -= amount
            self.sessions[sid] = state
            self._save_unlocked(sid, state)
        self._wake_waiters(sid)
    def settle(self, sid, amount, response):
        self._validate_session_id(sid)
        with self._locked(sid):
            state = self._state_for_update(sid)
            if state is None:
                raise BudgetError("token_budget_missing_reservation")
            if state.get("terminal"):
                raise BudgetError("token_budget_session_already_recorded")
            usage = response.get("usage") if isinstance(response, dict) else None
            if not isinstance(usage, dict):
                raise BudgetError("token_budget_missing_usage")
            prompt = usage.get("prompt_tokens")
            generated = usage.get("completion_tokens")
            details = usage.get("prompt_tokens_details")
            cached = details.get("cached_tokens") if isinstance(details, dict) else None
            if cached is None:
                cached = usage.get("cached_tokens")
            if any(type(value) is not int for value in (prompt, generated, cached)):
                raise BudgetError("token_budget_missing_or_invalid_cache_usage")
            if not 0 <= cached <= prompt <= self.input_bound:
                raise BudgetError("token_budget_usage_outside_certified_bound")
            if not 0 <= generated <= amount - self.input_bound:
                raise BudgetError("token_budget_usage_outside_certified_bound")
            reservations = state.get("reservations")
            if not isinstance(reservations, list) or amount not in reservations:
                raise BudgetError("token_budget_unknown_reservation")
            if type(state.get("reserved")) is not int or state["reserved"] < amount:
                raise BudgetError("token_budget_reservation_corrupt")
            reservations.remove(amount)
            cost = prompt - cached + generated
            state["prompt_tokens"] = state.get("prompt_tokens", 0) + prompt
            state["cached_input_tokens"] = state.get("cached_input_tokens", 0) + cached
            state["generated_tokens"] = state.get("generated_tokens", 0) + generated
            state["used"] += cost
            state["reserved"] -= amount
            if getattr(self, "interrupt_actual", False) and state["used"] >= self.limit:
                state["status"] = "exhausted"
                state["overshoot"] = state["used"] - self.limit
            self.sessions[sid] = state
            self._save_unlocked(sid, state)
        self._wake_waiters(sid)

    def fail(self, sid):
        self._validate_session_id(sid)
        with self._locked(sid):
            state = self._state_for_update(sid)
            if state is None:
                return
            if getattr(self, "interrupt_actual", False) and state["used"] >= self.limit:
                # Cancelling another in-flight request after exhaustion must
                # not overwrite the measured interrupt reason.
                self._save_unlocked(sid, state)
                return
            state["status"] = "unknown_usage_fail_closed"
            state["terminal"] = True
            self.sessions[sid] = state
            self._save_unlocked(sid, state)
        self._wake_waiters(sid)

    def finish(self, sid):
        self._validate_session_id(sid)
        with self._locked(sid):
            state = self._state_for_update(sid)
            if state is None:
                return
            if state.get("status") == "active" and state.get("reserved", 0):
                state["status"] = "unknown_usage_fail_closed"
            elif state.get("status") == "active":
                state["status"] = "finished"
            state["terminal"] = True
            self._save_unlocked(sid, state)
            self.sessions.pop(sid, None)
        self._wake_waiters(sid)
