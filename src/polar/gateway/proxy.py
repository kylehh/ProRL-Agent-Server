"""HTTP client for forwarding requests to an OpenAI-compatible inference server.

Backend differences (request params, response shape) are isolated in the
``InferenceEngine`` strategy this client holds; the HTTP/streaming/pause logic
here is backend-agnostic.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any

import httpx

from polar.gateway.engine import InferenceEngine, TrainingSignalAlignmentError

logger = logging.getLogger(__name__)


class UpstreamError(RuntimeError):
    """Base class for upstream gateway failures."""


class UpstreamHTTPError(UpstreamError):
    """Raised when the upstream returns a non-2xx status."""

    def __init__(self, status_code: int, body: dict[str, Any] | str | None = None):
        self.status_code = status_code
        self.body = body
        super().__init__(self._build_message(status_code, body))

    @staticmethod
    def _build_message(status_code: int, body: dict[str, Any] | str | None) -> str:
        if isinstance(body, dict):
            error = body.get("error")
            if isinstance(error, dict):
                message = error.get("message")
                if isinstance(message, str) and message:
                    return message
            message = body.get("message")
            if isinstance(message, str) and message:
                return message
        if isinstance(body, str) and body:
            return body
        return f"Upstream request failed with status {status_code}"


class UpstreamTimeoutError(UpstreamError):
    """Raised when the upstream times out."""


class UpstreamTransportError(UpstreamError):
    """Raised for connection and transport failures."""


class InferenceClient:
    """Direct httpx client to an inference server's OpenAI-compatible API.

    Per-call bound comes from the session's remaining-timeout budget
    (`_await_with_budget` at the gateway node). The internal httpx timeout
    is a high liveness ceiling so that a stuck engine can't pin a request
    past the session deadline. The ``engine`` strategy injects backend-specific
    request params and canonicalizes responses.
    """

    _DEFAULT_REQUEST_TIMEOUT_SECONDS = 900.0
    _DEFAULT_TRAINING_SIGNAL_ATTEMPTS = 2
    _DEFAULT_RETRY_BACKOFF_SECONDS = 1.0
    _SESSION_FINAL_TIMEOUT_SECONDS = 30.0
    _IDENTITY_HEADER_ALLOWLIST = (
        "x-dynamo-session-id",
        "x-dynamo-parent-session-id",
    )

    def __init__(
        self,
        base_url: str,
        engine: InferenceEngine,
        *,
        request_timeout_seconds: float | None = None,
        attempt_timeout_seconds: float | None = None,
        max_attempts: int | None = None,
        retry_backoff_seconds: float | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.engine = engine
        self._request_timeout_seconds = (
            request_timeout_seconds
            if request_timeout_seconds is not None
            else self._positive_float_env(
                "POLAR_UPSTREAM_REQUEST_TIMEOUT_SECONDS",
                self._DEFAULT_REQUEST_TIMEOUT_SECONDS,
            )
        )
        self._attempt_timeout_seconds = (
            attempt_timeout_seconds
            if attempt_timeout_seconds is not None
            else self._positive_float_env(
                "POLAR_UPSTREAM_ATTEMPT_TIMEOUT_SECONDS",
                self._request_timeout_seconds,
            )
        )
        self._max_attempts = (
            max_attempts
            if max_attempts is not None
            else self._positive_int_env(
                "POLAR_UPSTREAM_MAX_ATTEMPTS",
                self._DEFAULT_TRAINING_SIGNAL_ATTEMPTS,
            )
        )
        self._retry_backoff_seconds = (
            retry_backoff_seconds
            if retry_backoff_seconds is not None
            else self._nonnegative_float_env(
                "POLAR_UPSTREAM_RETRY_BACKOFF_SECONDS",
                self._DEFAULT_RETRY_BACKOFF_SECONDS,
            )
        )
        if self._request_timeout_seconds <= 0:
            raise ValueError("request_timeout_seconds must be positive")
        if self._attempt_timeout_seconds <= 0:
            raise ValueError("attempt_timeout_seconds must be positive")
        if self._max_attempts <= 0:
            raise ValueError("max_attempts must be positive")
        if self._retry_backoff_seconds < 0:
            raise ValueError("retry_backoff_seconds must be nonnegative")
        self._client: httpx.AsyncClient | None = None
        self._programs_by_owner: dict[str, set[str]] = {}
        self._model_by_owner: dict[str, str] = {}
        self._generation_paused = False
        self._inflight_generations = 0
        self._generation_condition = asyncio.Condition()

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(self._attempt_timeout_seconds, connect=30),
            )
        return self._client

    @staticmethod
    def _positive_float_env(name: str, default: float) -> float:
        raw = os.getenv(name)
        if raw is None:
            return default
        value = float(raw)
        if value <= 0:
            raise ValueError(f"{name} must be positive")
        return value

    @staticmethod
    def _nonnegative_float_env(name: str, default: float) -> float:
        raw = os.getenv(name)
        if raw is None:
            return default
        value = float(raw)
        if value < 0:
            raise ValueError(f"{name} must be nonnegative")
        return value

    @staticmethod
    def _positive_int_env(name: str, default: int) -> int:
        raw = os.getenv(name)
        if raw is None:
            return default
        value = int(raw)
        if value <= 0:
            raise ValueError(f"{name} must be positive")
        return value

    async def _read_error_body(self, response: httpx.Response) -> dict[str, Any] | str | None:
        content = await response.aread()
        if not content:
            return None

        text = content.decode("utf-8", errors="replace").strip()
        if not text:
            return None

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text

    async def _raise_for_status(self, response: httpx.Response) -> None:
        if response.is_success:
            return

        body = await self._read_error_body(response)
        await response.aclose()
        raise UpstreamHTTPError(response.status_code, body)

    @staticmethod
    def _translate_transport_error(exc: httpx.RequestError) -> UpstreamError:
        if isinstance(exc, httpx.TimeoutException):
            return UpstreamTimeoutError("Upstream request timed out")
        return UpstreamTransportError(f"Upstream request failed: {exc}")

    async def completion(self, request, *, identity_headers=None, owner_session_id=None):
        root = os.getenv("POLAR_SESSION_TOKEN_BUDGET_DIR")
        if root is None:
            return await self._completion_unbudgeted(
                request, identity_headers=identity_headers, owner_session_id=owner_session_id)
        from polar.gateway.token_budget import SessionTokenBudget, BudgetError
        # Reserve once for the logical request. Upstream retries reuse the same
        # request and seed, and the successful response settles the reservation.
        # A final failure still marks usage unknown and fails the session closed.
        if not hasattr(self, "_session_token_budget"):
            if not hasattr(self, "_session_token_budget_init"):
                self._session_token_budget_init = asyncio.create_task(
                    asyncio.to_thread(SessionTokenBudget, root))
            self._session_token_budget = await asyncio.shield(self._session_token_budget_init)
        budget = self._session_token_budget
        try:
            amount = await budget.reserve_async(owner_session_id, request)
        except (BudgetError, OSError, ValueError) as exc:
            if isinstance(exc, OSError) and owner_session_id in budget.sessions:
                budget.sessions[owner_session_id]["status"] = "evidence_failure"
            raise UpstreamHTTPError(400, {"error": {
                "type": "invalid_request_error",
                "code": "session_token_budget_stopped",
                "message": str(exc)}}) from exc
        try:
            response = await self._completion_unbudgeted(
                request, identity_headers=identity_headers, owner_session_id=owner_session_id)
            await budget.settle_async(owner_session_id, amount, response)
            return response
        except BaseException as exc:
            if getattr(exc, "nothing_generated", False):
                # Refused before any token was generated: usage is known to be zero.
                try:
                    await budget._run_off_thread(budget._release_reservation, owner_session_id, amount)
                except (OSError, BudgetError):
                    logger.exception("Token budget release failed for %s", owner_session_id)
                raise
            try:
                await budget.fail_async(owner_session_id)
            except (OSError, BudgetError):
                logger.exception("Token budget failure evidence write failed for %s", owner_session_id)
                if owner_session_id in budget.sessions:
                    budget.sessions[owner_session_id]["status"] = "evidence_failure"
            if isinstance(exc, Exception):
                raise UpstreamHTTPError(400, {"error": {
                    "type": "invalid_request_error",
                    "code": "session_token_budget_unknown_usage",
                    "message": "token_budget_unknown_usage_fail_closed: " + str(exc)}}) from exc
            raise

    async def _completion_unbudgeted(
        self,
        request: dict[str, Any],
        *,
        identity_headers: dict[str, str] | None = None,
        owner_session_id: str | None = None,
    ) -> dict[str, Any]:
        """Non-streaming chat completion. Returns the full JSON response."""
        client = await self._get_client()
        from copy import deepcopy

        request_copy = deepcopy(request)
        request_copy.pop("stream", None)
        request_copy["stream"] = False
        if getattr(self.engine, "prepare_in_thread", False):
            request_copy = await asyncio.to_thread(self.engine.prepare_request, request_copy)
            request["seed"] = request_copy["sampling_params"]["sampling_seed"]
        else:
            request_copy = self.engine.prepare_request(request_copy)
        if self.engine.name == "dynamo":
            # Storage receives the caller request, not this prepared copy.
            # Preserve the exact forwarded seed in its raw request evidence.
            request["seed"] = request_copy["seed"]
        self._remember_program(owner_session_id, identity_headers, request_copy)
        upstream_headers = {"Content-Type": "application/json"}
        for name in self._IDENTITY_HEADER_ALLOWLIST:
            value = (identity_headers or {}).get(name)
            if value:
                upstream_headers[name] = value
        try:
            return await asyncio.wait_for(
                self._completion_with_retries(
                    client,
                    request_copy,
                    upstream_headers,
                ),
                timeout=self._request_timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            raise UpstreamTimeoutError(
                "Upstream request exceeded the "
                f"{self._request_timeout_seconds:g}s total timeout"
            ) from exc

    def _remember_program(
        self,
        owner_session_id: str | None,
        identity_headers: dict[str, str] | None,
        request: dict[str, Any],
    ) -> None:
        if not getattr(self.engine, "finalize_programs", True):
            return
        if not owner_session_id or not identity_headers:
            return
        program_id = str(identity_headers.get("x-dynamo-session-id") or "").strip()
        model = str(request.get("model") or "").strip()
        if not program_id or not model:
            return
        self._programs_by_owner.setdefault(owner_session_id, set()).add(program_id)
        self._model_by_owner[owner_session_id] = model

    async def finalize_session(self, owner_session_id: str) -> int:
        """Release all Dynamo programs observed for one rollout session."""
        if hasattr(self, "_session_token_budget"):
            from polar.gateway.token_budget import BudgetError
            try:
                await self._session_token_budget.finish_async(owner_session_id)
            except (OSError, BudgetError):
                logger.exception("Token budget terminal evidence write failed for %s", owner_session_id)
        program_ids = sorted(self._programs_by_owner.pop(owner_session_id, set()))
        model = self._model_by_owner.pop(owner_session_id, None)
        if not program_ids or not model:
            return 0

        client = await self._get_client()

        async def finalize(program_id: str) -> None:
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": "session complete"}],
                    "max_tokens": 1,
                    "stream": False,
                },
                headers={
                    "Content-Type": "application/json",
                    "x-dynamo-session-id": program_id,
                    "x-dynamo-session-final": "true",
                },
                timeout=self._SESSION_FINAL_TIMEOUT_SECONDS,
            )
            await self._raise_for_status(response)
            await response.aread()

        results = await asyncio.gather(
            *(finalize(program_id) for program_id in program_ids),
            return_exceptions=True,
        )
        failures = [result for result in results if isinstance(result, BaseException)]
        if failures:
            logger.warning(
                "Failed to finalize %d/%d Dynamo programs for rollout session %s: %s",
                len(failures),
                len(program_ids),
                owner_session_id,
                failures[0],
            )
        released = len(program_ids) - len(failures)
        logger.info(
            "Finalized %d/%d Dynamo programs for rollout session %s",
            released,
            len(program_ids),
            owner_session_id,
        )
        return released

    async def _completion_with_retries(
        self,
        client: httpx.AsyncClient,
        request: dict[str, Any],
        upstream_headers: dict[str, str],
    ) -> dict[str, Any]:
        for attempt in range(1, self._max_attempts + 1):
            retry_error: UpstreamError | None = None
            await self._acquire_generation_slot()
            try:
                resp = await client.post(
                    getattr(self.engine, "completion_endpoint", "/v1/chat/completions"),
                    json=request,
                    headers=upstream_headers,
                )
            except httpx.RequestError as exc:
                translated = self._translate_transport_error(exc)
                if isinstance(exc, httpx.ReadTimeout) or attempt == self._max_attempts:
                    raise translated from exc
                retry_error = translated
            finally:
                await self._release_generation_slot()

            if retry_error is not None:
                await self._wait_before_retry(attempt, retry_error)
                continue

            try:
                await self._raise_for_status(resp)
            except UpstreamHTTPError as exc:
                if (
                    exc.status_code not in {408, 429, 500, 502, 503, 504}
                    or attempt == self._max_attempts
                ):
                    raise
                await self._wait_before_retry(attempt, exc)
                continue
            try:
                decode = getattr(self.engine, "decode_response", None)
                payload = decode(resp) if decode else resp.json()
                if getattr(self.engine, "completion_endpoint", None) != "/generate":
                    choices = payload.get("choices") if isinstance(payload, dict) else None
                    if not isinstance(choices, list) or not choices:
                        raise TrainingSignalAlignmentError("Upstream response contains zero completion choices")
                response = self.engine.attach_request_metadata(request, payload)
                return self.engine.normalize_response(response)
            except (TrainingSignalAlignmentError, json.JSONDecodeError) as exc:
                if attempt == self._max_attempts:
                    raise UpstreamTransportError(
                        "Upstream returned incomplete training signals after "
                        f"{attempt} attempts: {exc}"
                    ) from exc
                await self._wait_before_retry(attempt, exc)

        raise AssertionError("unreachable")

    async def _wait_before_retry(self, attempt: int, exc: Exception) -> None:
        logger.warning(
            "Retrying completion after recoverable upstream failure "
            "(attempt %d/%d, backoff %.1fs): %s",
            attempt,
            self._max_attempts,
            self._retry_backoff_seconds,
            exc,
        )
        if self._retry_backoff_seconds:
            await asyncio.sleep(self._retry_backoff_seconds)

    async def _acquire_generation_slot(self) -> None:
        async with self._generation_condition:
            await self._generation_condition.wait_for(lambda: not self._generation_paused)
            self._inflight_generations += 1

    async def _release_generation_slot(self) -> None:
        async with self._generation_condition:
            self._inflight_generations -= 1
            self._generation_condition.notify_all()

    async def pause_generation(self, *, timeout_seconds: float = 300.0) -> dict[str, Any]:
        """Block new generation requests and wait for current inference calls to drain."""
        async with self._generation_condition:
            self._generation_paused = True
            self._generation_condition.notify_all()
            await asyncio.wait_for(
                self._generation_condition.wait_for(lambda: self._inflight_generations == 0),
                timeout=timeout_seconds,
            )
            return self.generation_status()

    async def resume_generation(self) -> dict[str, Any]:
        async with self._generation_condition:
            self._generation_paused = False
            self._generation_condition.notify_all()
            return self.generation_status()

    def generation_status(self) -> dict[str, Any]:
        return {
            "paused": self._generation_paused,
            "inflight": self._inflight_generations,
            "base_url": self.base_url,
            "engine": self.engine.name,
        }

    async def list_models(self) -> dict[str, Any]:
        """Passthrough GET /v1/models."""
        client = await self._get_client()
        try:
            resp = await client.get("/v1/models")
        except httpx.RequestError as exc:
            raise self._translate_transport_error(exc) from exc
        await self._raise_for_status(resp)
        return resp.json()

    async def health(self) -> dict[str, Any]:
        """Passthrough GET /health."""
        client = await self._get_client()
        try:
            resp = await client.get("/health")
        except httpx.RequestError as exc:
            raise self._translate_transport_error(exc) from exc
        await self._raise_for_status(resp)
        content = await resp.aread()
        if not content:
            return {"status": "ok"}

        text = content.decode("utf-8", errors="replace").strip()
        if not text:
            return {"status": "ok"}

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"status": "ok", "body": text}

    async def close(self):
        if self._client and not self._client.is_closed:
            await self._client.aclose()
