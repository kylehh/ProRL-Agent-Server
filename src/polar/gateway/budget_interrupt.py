"""Interrupt the agent process group after measured session usage reaches its limit."""
import asyncio
import hashlib
import json
import os
import shlex
from pathlib import Path


def wrap_agent_command(command):
    if os.environ.get("POLAR_TOKEN_BUDGET_MODE") != "interrupt_actual":
        return command
    code = (
        "import os,subprocess,sys; "
        "p=subprocess.Popen(sys.argv[1],shell=True,start_new_session=True); "
        "open('/polar/session/agent-process-group.pid','w').write(str(p.pid)); "
        "sys.exit(p.wait())"
    )
    return "python3 -c " + shlex.quote(code) + " " + shlex.quote(command)


async def run_with_budget_interrupt(operation, runtime, session_id, *, terminal_store=None,
                                    interrupt_runtime=True):
    root = os.environ.get("POLAR_SESSION_TOKEN_BUDGET_DIR")
    if os.environ.get("POLAR_TOKEN_BUDGET_MODE") != "interrupt_actual" or not root:
        return await operation
    path = Path(root) / (hashlib.sha256(session_id.encode()).hexdigest() + ".json")
    def exhausted():
        if not path.exists():
            return False
        state = json.loads(path.read_text())
        return state["used"] >= state["limit"]
    task = asyncio.ensure_future(operation)
    try:
        while not task.done():
            if await asyncio.to_thread(exhausted):
                if terminal_store is not None:
                    terminal_store.record_budget_terminal(
                        session_id, reason="budget_policy_stop",
                        code="session_token_budget_stopped")
                if not interrupt_runtime:
                    # A host SDK has no sandbox CLI process group. Await its
                    # cancellation/finally handlers before building partial data.
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                    from polar.agent.models import AgentRunResult
                    return AgentRunResult(status="timeout", return_code=-1,
                        error="Host agent stopped at the measured session token budget")
                # The group contains the CLI, subagents, and foreground tools.
                # Keep the container alive so fresh grading can use its patch.
                code = (
                    "import os,signal,time; "
                    "pid=int(open('/polar/session/agent-process-group.pid').read()); "
                    "os.killpg(pid,signal.SIGTERM); time.sleep(2); "
                    "\ntry: os.killpg(pid,signal.SIGKILL)\nexcept ProcessLookupError: pass"
                )
                await runtime.exec("python3 -c " + shlex.quote(code), timeout_sec=10)
                return await task
            await asyncio.wait({task}, timeout=0.25)
        if terminal_store is not None and await asyncio.to_thread(exhausted):
            terminal_store.record_budget_terminal(
                session_id, reason="budget_policy_stop",
                code="session_token_budget_stopped")
        return await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
