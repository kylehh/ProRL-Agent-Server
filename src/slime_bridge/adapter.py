"""Convert Polar rollout results into Slime samples.

Every trace in ``Trajectory.traces`` becomes one Slime ``Sample``.  All
samples produced from the same session share ``Sample.group_id`` so Slime
0.3.0's loss reducer counts the trajectory once even when it fans out into
multiple trace samples.  Builders own trace curation and per-token loss masks
— the adapter does not infer trainable positions from bridge details. Traces
that lack training tokens are dropped and represented as fully masked samples
so callers can keep the rest of the group trainable.
"""

from __future__ import annotations

import base64
from copy import deepcopy
import hashlib
import inspect
import logging
import math
import sys
from typing import Any, TYPE_CHECKING

import numpy as np

from slime_bridge._messages import messages_to_text

if TYPE_CHECKING:
    from polar.rollout.models import SessionResult
    from polar.trajectory.models import Trace

logger = logging.getLogger(__name__)

_QWEN_EOT_TOKEN_ID = 151645


class RolloutLogprobError(ValueError):
    """Raised when a trainable Polar trace lacks aligned rollout logprobs."""


def session_result_to_samples(
    result: "SessionResult",
    group_index: int,
    *,
    trajectory_index: int,
    reward_key: str = "score",
    max_tokens: int | None = None,
    routing_replay_num_layers: int | None = None,
) -> list[Any]:
    """Convert one Polar session result into Slime samples — one per trace.

    Every usable trace becomes an independent Sample sharing the same
    ``group_id`` key. Slime's loss reducer then averages all trace
    contributions as one trajectory, while the reward post-processor can still
    assign each trace its own advantage.

    Traces with empty tokens or exceeding ``max_tokens`` are dropped
    (logged). If *all* traces are dropped we emit a single zero-gradient
    placeholder so Slime's flattener doesn't crash on an empty list and
    the rest of the group can still train.
    """
    Sample = _load_sample_type()
    traces = result.trajectory.traces
    samples: list[Any] = []
    for trace_index, trace in enumerate(traces):
        sample = _build_sample(
            Sample=Sample,
            result=result,
            trace=trace,
            trace_index=trace_index,
            group_index=group_index,
            index=trajectory_index,
            reward_key=reward_key,
            max_tokens=max_tokens,
            routing_replay_num_layers=routing_replay_num_layers,
        )
        if sample is not None:
            samples.append(sample)

    if samples:
        return samples

    logger.warning(
        "Session %s: no usable trace (traces=%d, max_tokens=%s); emitting dummy placeholder",
        result.session_id, len(traces), max_tokens,
    )
    return [_build_dummy_sample(
        Sample=Sample,
        result=result,
        group_index=group_index,
        index=trajectory_index,
        reward_key=reward_key,
    )]


def _build_sample(
    *,
    Sample: Any,
    result: "SessionResult",
    trace: "Trace",
    trace_index: int,
    group_index: int,
    index: int,
    reward_key: str,
    max_tokens: int | None = None,
    routing_replay_num_layers: int | None = None,
) -> Any | None:
    prompt_ids = list(trace.prompt_ids)
    response_ids = list(trace.response_ids)

    if not prompt_ids or not response_ids:
        logger.warning(
            "Dropping trace %d from session %s: missing tokens (prompt=%d, response=%d)",
            trace_index, result.session_id, len(prompt_ids), len(response_ids),
        )
        return None

    total_len = len(prompt_ids) + len(response_ids)
    if max_tokens is not None and total_len > max_tokens:
        logger.warning(
            "Dropping trace %d from session %s: total_len=%d > max_tokens=%d",
            trace_index, result.session_id, total_len, max_tokens,
        )
        return None

    prompt_messages = deepcopy(trace.prompt_messages)
    response_messages = deepcopy(trace.response_messages)
    response_text = messages_to_text(response_messages)

    status = _sample_status(Sample, result, trace)
    reward_value = _reward_value(trace)
    deferred_metadata_ref = _deferred_metadata_ref(
        Sample,
        trace,
        session_id=result.session_id,
        trace_index=trace_index,
        total_tokens=total_len,
        response_tokens=len(response_ids),
        routing_num_layers=routing_replay_num_layers,
        terminal_token_id=_terminal_token_id(trace, response_ids),
    )
    uploaded_metadata = None

    trainable = status not in (Sample.Status.ABORTED, Sample.Status.FAILED)
    loss_mask = _loss_mask_from_trace(
        trace,
        len(response_ids),
        require_loss_mask=trainable,
        session_id=result.session_id,
        trace_index=trace_index,
    )
    if status in (Sample.Status.ABORTED, Sample.Status.FAILED):
        loss_mask = [0] * len(response_ids)
    elif (
        deferred_metadata_ref is not None
        and deferred_metadata_ref.get("terminal_token_id") is not None
    ):
        # Do this before Miles computes whole-rollout mask sums. Trainer-side
        # mutation would leave the global denominator stale.
        loss_mask[-1] = 0
    response_log_probs = None
    if deferred_metadata_ref is None:
        response_log_probs = _extract_rollout_log_probs(
            trace,
            response_ids=response_ids,
            loss_mask=loss_mask,
            require_trainable_logprobs=trainable,
            session_id=result.session_id,
            trace_index=trace_index,
            uploaded_metadata=uploaded_metadata,
        )
    weight_versions = _sample_weight_versions(
        Sample,
        trace,
        _extract_weight_versions(trace, uploaded_metadata),
        prompt_len=len(prompt_ids),
        response_len=len(response_ids),
    )
    rollout_routed_experts = None
    if deferred_metadata_ref is None:
        rollout_routed_experts = _extract_routed_experts(
            trace,
            num_tokens=total_len - 1,
            num_layers=routing_replay_num_layers,
            uploaded_metadata=uploaded_metadata,
        )

    prompt_value = prompt_messages if prompt_messages else ""

    polar_metadata: dict[str, Any] = {
        "node_id": result.node_id,
        "result_metadata": deepcopy(getattr(result, "metadata", {}) or {}),
        "result_error": result.error,
        "session_id": result.session_id,
        "session_status": result.status,
        "task_id": result.task_id,
        "timing": result.timing.model_dump(mode="python"),
        "trace_index": trace_index,
        "trace_metadata": deepcopy(getattr(trace, "metadata", {}) or {}),
        "trajectory_error": result.trajectory.error,
        "trajectory_metadata": deepcopy(result.trajectory.metadata),
        "trajectory_status": result.trajectory.status,
        # Preserved for the longest-trace wandb artifact dump; training reads
        # tokens+logprobs, not these.
        "trace_debug": {
            "finish_reason": trace.finish_reason,
            "response_messages": deepcopy(response_messages),
        },
    }
    polar_metadata.update(_scheduler_metadata(result, trace))

    return _construct_sample(
        Sample=Sample,
        group_index=group_index,
        index=index,
        rollout_id=index,
        prompt=prompt_value,
        tokens=prompt_ids + response_ids,
        response=response_text,
        response_length=len(response_ids),
        group_id=index,
        reward={reward_key: reward_value},
        loss_mask=loss_mask,
        weight_versions=weight_versions,
        rollout_log_probs=response_log_probs,
        rollout_routed_experts=rollout_routed_experts,
        rollout_metadata_ref=deferred_metadata_ref,
        status=status,
        session_id=result.session_id,
        metadata={"polar": polar_metadata},
    )


def _deferred_metadata_ref(
    Sample: Any,
    trace: "Trace",
    *,
    session_id: str,
    trace_index: int,
    total_tokens: int,
    response_tokens: int,
    routing_num_layers: int | None,
    terminal_token_id: int | None,
) -> dict[str, Any] | None:
    """Return a small trainer-side reference when the Sample API supports it.

    Older Slime Sample classes do not declare ``rollout_metadata_ref``. For
    those classes, return ``None`` so the compatibility path loads metadata
    eagerly as before.
    """

    uri = trace.engine_data.get("metadata_upload_uri")
    if uri is None:
        return None
    if not isinstance(uri, str) or not uri.strip():
        raise ValueError("metadata_upload_uri must be a non-empty string")
    if "rollout_metadata_ref" not in inspect.signature(Sample).parameters:
        raise RuntimeError(
            "Dynamo metadata upload requires a trainer Sample with "
            "rollout_metadata_ref support; eager ProRL loading is disabled"
        )

    request_id = trace.engine_data.get("metadata_upload_request_id")
    if not isinstance(request_id, str) or not request_id.strip():
        raise ValueError(
            "deferred Dynamo metadata is missing metadata_upload_request_id"
        )
    program_id = None
    thunderagent = trace.engine_data.get("thunderagent")
    if isinstance(thunderagent, dict) and thunderagent.get("program_id") is not None:
        raw_program_id = thunderagent["program_id"]
        if not isinstance(raw_program_id, str) or not raw_program_id.strip():
            raise ValueError("thunderagent program_id must be a non-empty string")
        program_id = raw_program_id.strip()

    try:
        import fsspec
    except ImportError as exc:
        raise RuntimeError("deferred Dynamo metadata requires fsspec") from exc

    normalized_uri = uri.strip()
    try:
        fs, path = fsspec.core.url_to_fs(normalized_uri)
        size = int(fs.info(path)["size"])
        digest = hashlib.sha256()
        bytes_read = 0
        with fs.open(path, "rb") as source:
            while chunk := source.read(1024 * 1024):
                bytes_read += len(chunk)
                digest.update(chunk)
    except Exception as exc:
        raise RuntimeError(
            f"failed to stat deferred Dynamo metadata at {normalized_uri}"
        ) from exc
    if size <= 0:
        raise ValueError(f"deferred Dynamo metadata is empty at {normalized_uri}")
    if bytes_read != size:
        raise RuntimeError(
            f"deferred Dynamo metadata changed while hashing at {normalized_uri}"
        )

    return {
        "schema_version": 1,
        "uri": normalized_uri,
        "compressed_bytes": size,
        "sha256": digest.hexdigest(),
        "session_id": session_id,
        "trace_index": trace_index,
        "request_id": request_id.strip(),
        "program_id": program_id,
        "finish_reason": trace.finish_reason,
        "total_tokens": total_tokens,
        "response_tokens": response_tokens,
        "routing_num_layers": routing_num_layers,
        "terminal_token_id": terminal_token_id,
    }


def _terminal_token_id(trace: "Trace", response_ids: list[int]) -> int | None:
    if (
        trace.finish_reason in {"stop", "tool_calls", "stop_sequence", "end_turn"}
        and response_ids
        and response_ids[-1] == _QWEN_EOT_TOKEN_ID
    ):
        return _QWEN_EOT_TOKEN_ID
    return None


def _extract_weight_versions(
    trace: "Trace", uploaded_metadata: dict[str, Any] | None = None
) -> list[str]:
    value = trace.engine_data.get("weight_version")
    uploaded_value = (
        uploaded_metadata.get("weight_version")
        if uploaded_metadata is not None
        else None
    )
    if (
        value is not None
        and uploaded_value is not None
        and str(value) != str(uploaded_value)
    ):
        raise ValueError(
            "inline and deferred Dynamo weight_version values do not match: "
            f"{value!r} != {uploaded_value!r}"
        )
    if value is None:
        value = uploaded_value
    return [] if value is None else [str(value)]


def _sample_weight_versions(
    Sample: Any, trace: "Trace", versions: list[str], *, prompt_len: int, response_len: int
) -> list[Any]:
    """Miles records versions per model call, as spans over the sample's tokens; Slime takes strings."""
    types_module = sys.modules[Sample.__module__]
    per_call = getattr(types_module, "WeightVersionsPerCall", None)
    if per_call is None:
        return versions
    calls = len(trace.metadata.get("completion_metadata") or [None])
    merged = trace.metadata.get("calls")  # prefix_merging: each call's engine data, even for one call
    if merged is not None or calls > 1:
        if versions or merged is None or len(merged) != calls:
            raise ValueError(
                f"merged trace spans {calls} model calls; Miles needs per-call weight versions"
            )
        return [
            _call_weight_versions(types_module, call["engine_data"],
                                  output_end=prompt_len + call["response_end"],
                                  output_tokens=call["response_tokens"])
            for call in merged
            if call["engine_data"].get("weight_version") is not None
        ]
    if not versions:
        return []
    return [_call_weight_versions(types_module, trace.engine_data, output_end=prompt_len + response_len,
                                  output_tokens=response_len, version=versions[-1])]


def _call_weight_versions(
    types_module: Any, engine_data: dict[str, Any], *, output_end: int, output_tokens: int,
    version: str | None = None,
) -> Any:
    """One model call's versions, as spans over the sample's tokens ending at output_end."""
    per_call = types_module.WeightVersionsPerCall
    if engine_data.get("output_token_logprobs"):
        # SGLang's own spans: a call retracted by a weight update finishes on the new version.
        return per_call.from_meta_info(engine_data, output_end=output_end)
    start = output_end - output_tokens
    span = types_module.WeightVersionSpan(
        version=version or engine_data["weight_version"], abs_start=start, abs_end=output_end
    )
    return per_call(spans=[span], output_start=start, prompt_tokens=start)


def _extract_routed_experts(
    trace: "Trace",
    *,
    num_tokens: int,
    num_layers: int | None,
    uploaded_metadata: dict[str, Any] | None = None,
) -> np.ndarray | None:
    """Decode Dynamo's base64 int32 replay buffer with exact shape checks."""
    encoded = trace.engine_data.get("routed_experts")
    if encoded is None and uploaded_metadata is not None:
        encoded = uploaded_metadata.get("routed_experts")
    if num_layers is None:
        return None
    if not isinstance(encoded, str) or not encoded:
        raise ValueError("routing replay is enabled but trace has no routed_experts payload")
    if num_tokens <= 0 or num_layers <= 0:
        raise ValueError(
            f"invalid routed_experts dimensions: tokens={num_tokens}, layers={num_layers}"
        )
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, TypeError) as exc:
        raise ValueError("routed_experts is not valid base64") from exc
    if len(raw) % np.dtype(np.int32).itemsize:
        raise ValueError("routed_experts byte length is not int32-aligned")
    values = np.frombuffer(raw, dtype=np.int32)
    rows_per_expert = num_tokens * num_layers
    if values.size == 0 or values.size % rows_per_expert:
        raise ValueError(
            "routed_experts element count is not divisible by "
            f"tokens*layers ({values.size} vs {num_tokens}*{num_layers})"
        )
    topk = values.size // rows_per_expert
    return values.reshape(num_tokens, num_layers, topk).copy()


def _build_dummy_sample(
    *,
    Sample: Any,
    result: "SessionResult",
    group_index: int,
    index: int,
    reward_key: str,
) -> Any:
    """Fully masked placeholder for a session with no usable trace.

    This carries no policy, TIS, or KL contribution. It lets the scheduler
    accept a partially usable group while still surfacing empty sessions in
    Polar metrics.
    """
    polar_metadata: dict[str, Any] = {
        "node_id": result.node_id,
        "result_metadata": deepcopy(getattr(result, "metadata", {}) or {}),
        "result_error": result.error,
        "session_id": result.session_id,
        "session_status": result.status,
        "task_id": result.task_id,
        "timing": result.timing.model_dump(mode="python"),
        "trace_index": -1,
        "trajectory_error": result.trajectory.error,
        "trajectory_metadata": deepcopy(result.trajectory.metadata),
        "trajectory_status": result.trajectory.status,
        "placeholder": True,
    }
    polar_metadata.update(_scheduler_metadata(result, None))
    return _construct_sample(
        Sample=Sample,
        group_index=group_index,
        index=index,
        rollout_id=index,
        prompt="",
        tokens=[0, 0],
        response="",
        response_length=1,
        group_id=index,
        reward={reward_key: 0.0},
        loss_mask=[0],
        rollout_log_probs=[0.0],
        status=Sample.Status.ABORTED,
        remove_sample=True,
        session_id=result.session_id,
        metadata={"polar": polar_metadata},
    )


def _construct_sample(
    *,
    Sample: Any,
    group_id: int,
    session_id: str,
    rollout_id: int,
    **kwargs: Any,
) -> Any:
    """Construct a trainer sample across the Miles and Slime APIs.

    Miles uses ``rollout_id`` for sibling grouping. Older Slime builds declare
    ``group_id`` and ``session_id`` instead. Pass only the identity fields that
    the selected trainer constructor declares.
    """
    compatibility_fields = {
        "group_id": group_id,
        "session_id": session_id,
        "rollout_id": rollout_id,
    }
    parameters = inspect.signature(Sample).parameters
    accepts_extra_keywords = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    if accepts_extra_keywords:
        kwargs.update(compatibility_fields)
    else:
        kwargs.update(
            {
                name: value
                for name, value in compatibility_fields.items()
                if name in parameters
            }
        )

    if "rollout_metadata_ref" not in parameters:
        kwargs.pop("rollout_metadata_ref", None)
    return Sample(**kwargs)


def _reward_value(trace: "Trace") -> float:
    """Read the reward the evaluator already placed on the trace.

    Reward assignment is the evaluator's job (including any broadcasting
    from session-level outcomes). slime_bridge just consumes what's there.
    """
    return float(trace.reward) if trace.reward is not None else 0.0


def _scheduler_metadata(result: "SessionResult", trace: "Trace | None") -> dict[str, Any]:
    keys = {"group_id", "policy_version", "rollout_step"}
    merged: dict[str, Any] = {}
    for source in (
        getattr(result, "metadata", None),
        getattr(result.trajectory, "metadata", None),
        getattr(trace, "metadata", None) if trace is not None else None,
    ):
        if not isinstance(source, dict):
            continue
        for key in keys:
            if key in source:
                merged[key] = source[key]
    return merged


def _sample_status(Sample: Any, result: "SessionResult", trace: "Trace") -> Any:
    if _is_policy_truncation(result):
        return Sample.Status.TRUNCATED
    trajectory_status = result.trajectory.status
    if trajectory_status == "TIMEOUT" or result.status == "TIMEOUT":
        return Sample.Status.ABORTED
    if trajectory_status == "ERROR" or result.status == "ERROR" or result.error or result.trajectory.error:
        return Sample.Status.FAILED
    if trace.finish_reason == "length":
        return Sample.Status.TRUNCATED
    return Sample.Status.COMPLETED


def _is_policy_truncation(result: "SessionResult") -> bool:
    """Return true when a deliberate policy horizon stopped the session.

    Token-budget interrupts carry an authenticated gateway marker. Harbor's
    agent wall-clock horizon is reported as ``step N timed out``. Require at
    least one completed trace for the latter so an initialization timeout or
    an empty environment failure remains an infrastructure abort.
    """
    for metadata in (
        getattr(result, "metadata", None),
        getattr(result.trajectory, "metadata", None),
    ):
        if not isinstance(metadata, dict):
            continue
        terminal = metadata.get("polar_budget_terminal")
        if (
            isinstance(terminal, dict)
            and terminal.get("reason") == "budget_policy_stop"
            and terminal.get("code") == "session_token_budget_stopped"
        ):
            return True

    error = str(result.error or result.trajectory.error or "")
    words = error.split()
    return (
        result.status == "TIMEOUT"
        and bool(result.trajectory.traces)
        and len(words) == 4
        and words[0] == "step"
        and words[1].isdigit()
        and words[2:] == ["timed", "out"]
    )


def _extract_rollout_log_probs(
    trace: "Trace",
    *,
    response_ids: list[int],
    loss_mask: list[int],
    require_trainable_logprobs: bool,
    session_id: str,
    trace_index: int,
    uploaded_metadata: dict[str, Any] | None = None,
) -> list[float]:
    logprobs = trace.response_logprobs
    response_len = len(response_ids)
    if not logprobs and uploaded_metadata is not None:
        output_logprobs = uploaded_metadata.get("output_token_logprobs")
        if not isinstance(output_logprobs, list) or not output_logprobs:
            raise RolloutLogprobError(
                f"Session {session_id} trace {trace_index}: deferred metadata has no "
                "output_token_logprobs"
            )
        uploaded_ids: list[int] = []
        uploaded_logprobs: list[float] = []
        for item in output_logprobs:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                logprob, token_id = item[0], item[1]
            elif isinstance(item, dict):
                logprob = item.get("logprob", item.get("token_logprob"))
                token_id = item.get("token_id")
            else:
                raise RolloutLogprobError(
                    f"Session {session_id} trace {trace_index}: invalid deferred "
                    "output_token_logprobs entry"
                )
            try:
                uploaded_ids.append(int(token_id))
                value = float(logprob)
            except (TypeError, ValueError) as exc:
                raise RolloutLogprobError(
                    f"Session {session_id} trace {trace_index}: invalid deferred "
                    "token id or logprob"
                ) from exc
            if not math.isfinite(value):
                raise RolloutLogprobError(
                    f"Session {session_id} trace {trace_index}: "
                    "deferred logprob is not finite"
                )
            uploaded_logprobs.append(value)

        if uploaded_ids == response_ids:
            logprobs = uploaded_logprobs
        elif (
            trace.finish_reason in {"stop", "tool_calls", "stop_sequence", "end_turn"}
            and len(response_ids) == len(uploaded_ids) + 1
            and response_ids[:-1] == uploaded_ids
            and response_ids[-1] == _QWEN_EOT_TOKEN_ID
        ):
            logprobs = uploaded_logprobs + [0.0]
            loss_mask[-1] = 0
        else:
            raise RolloutLogprobError(
                f"Session {session_id} trace {trace_index}: deferred token IDs do not "
                "match response_ids"
            )
    if not logprobs:
        if require_trainable_logprobs and any(loss_mask):
            raise RolloutLogprobError(
                f"Session {session_id} trace {trace_index}: missing rollout_log_probs "
                "for trainable response tokens"
            )
        return [0.0] * response_len

    if len(logprobs) != response_len:
        raise RolloutLogprobError(
            f"Session {session_id} trace {trace_index}: rollout_log_probs length "
            f"{len(logprobs)} != response length {response_len}"
        )

    # response_logprobs is one float per response token (interstitials are 0.0,
    # masked out by loss_mask); the builder guarantees trainable tokens carry
    # their real sampled logprob.
    return [float(value) for value in logprobs]


def _loss_mask_from_trace(
    trace: "Trace",
    response_len: int,
    *,
    require_loss_mask: bool,
    session_id: str,
    trace_index: int,
) -> list[int]:
    """Read and validate the builder-assigned per-response-token loss mask."""
    mask = list(trace.loss_mask)
    if not mask:
        if require_loss_mask:
            raise RolloutLogprobError(
                f"Session {session_id} trace {trace_index}: missing loss_mask"
            )
        return [0] * response_len
    if len(mask) != response_len:
        raise RolloutLogprobError(
            f"Session {session_id} trace {trace_index}: loss_mask length "
            f"{len(mask)} != response length {response_len}"
        )
    return [1 if int(value) else 0 for value in mask]


def _load_sample_type() -> Any:
    try:
        from miles.utils.types import Sample
    except ImportError:
        try:
            from slime.utils.types import Sample
        except ImportError as exc:
            raise ImportError(
                "Miles or Slime is required to convert Polar rollouts into "
                "training samples. Ensure one trainer package is installed in "
                "the current environment."
            ) from exc
    return Sample
