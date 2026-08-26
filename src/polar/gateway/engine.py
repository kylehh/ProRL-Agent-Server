"""Inference backend strategies for the Polar gateway.

The gateway speaks the OpenAI Chat Completions API to an inference server.
Backends differ only in:

  1. the request params that make them emit the token ids + per-token logprobs
     Polar needs for training, and
  2. the exact shape of those fields in the response.

The base implements the canonical contract -- request ``logprobs`` (the one
training param every backend needs) and a pass-through response. A backend
overrides only what it does differently, via two hooks: ``prepare_request``
(extra request params) and ``normalize_response`` (response canonicalization).
Everything downstream -- storage, trace builder, transforms, slime adapter --
then sees one shape. The canonical shape is Polar's training output:

  - prompt token ids:   ``choice.input_token_ids`` (or ``response.prompt_token_ids``)
  - response token ids: ``choice.token_ids``       (or ``logprobs.content[].token_id``)
  - per-token logprobs: ``choice.logprobs.content[]`` with ``{token, token_id, logprob, ...}``

SGLang reaches this shape via source-supported prompt-token/meta-info extensions,
vLLM via ``return_token_ids``, and Dynamo via named ``nvext`` fields.
"""

from __future__ import annotations

from abc import ABC
from collections.abc import Mapping
import math
from typing import Any

from polar.gateway.identity import canonical_dynamo_identity_headers


class TrainingSignalAlignmentError(RuntimeError):
    """Raised when an inference response cannot provide exact rollout logprobs."""


class InferenceEngine(ABC):
    """Strategy for one OpenAI-compatible inference backend.

    The base encodes the canonical contract: request ``logprobs`` (the one
    training param every backend needs) and pass the response through
    unchanged. A backend overrides only what it does differently.
    """

    name: str

    def prepare_request(self, request: dict[str, Any]) -> dict[str, Any]:
        """Inject the request params this backend needs to emit training signals.

        ``logprobs`` is universal; subclasses add backend-specific params (e.g.
        token-id flags) on top via ``super().prepare_request(...)``.
        """
        request["logprobs"] = True
        return request

    def normalize_response(self, response: dict[str, Any]) -> dict[str, Any]:
        """Canonicalize the backend's response (in place) and return it.

        The default is a pass-through; a backend that differs from Polar's
        training shape overrides this.
        """
        return response

    def identity_headers(self, headers: Mapping[str, str]) -> dict[str, str]:
        """Return approved inference identity headers for this backend."""
        return {}

    @staticmethod
    def _stamp_token_ids_onto_logprobs(choice: dict[str, Any]) -> None:
        """Copy sampled token IDs onto OpenAI chat logprob entries when aligned."""

        token_ids = choice.get("token_ids")
        logprobs = choice.get("logprobs")
        if not isinstance(token_ids, list) or not isinstance(logprobs, dict):
            return
        content = logprobs.get("content")
        if not isinstance(content, list) or len(content) != len(token_ids):
            return
        for entry, token_id in zip(content, token_ids):
            if isinstance(entry, dict):
                entry.setdefault("token_id", token_id)


class SGLangEngine(InferenceEngine):
    """SGLang via its source-supported OpenAI-compatible extensions."""

    name = "sglang"

    def prepare_request(self, request: dict[str, Any]) -> dict[str, Any]:
        request = super().prepare_request(request)  # logprobs=True
        request["return_prompt_token_ids"] = True
        request["return_meta_info"] = True
        return request

    def normalize_response(self, response: dict[str, Any]) -> dict[str, Any]:
        choices = response.get("choices")
        if not isinstance(choices, list):
            return response
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            self._canonicalize_prompt_token_ids(choice)
            self._canonicalize_response_token_ids(choice)
            self._stamp_token_ids_onto_logprobs(choice)
            # return_meta_info is requested as an internal bridge to recover
            # token IDs from source SGLang; do not expose or store the duplicate
            # raw meta payload downstream.
            choice.pop("meta_info", None)
        return response

    @staticmethod
    def _canonicalize_prompt_token_ids(choice: dict[str, Any]) -> None:
        if choice.get("input_token_ids") is not None:
            return
        prompt_token_ids = choice.get("prompt_token_ids")
        if isinstance(prompt_token_ids, list):
            choice["input_token_ids"] = list(prompt_token_ids)

    @staticmethod
    def _canonicalize_response_token_ids(choice: dict[str, Any]) -> None:
        if isinstance(choice.get("token_ids"), list):
            return
        meta_info = choice.get("meta_info")
        if not isinstance(meta_info, dict):
            return
        output_logprobs = meta_info.get("output_token_logprobs")
        if not isinstance(output_logprobs, list):
            return

        token_metadata: list[tuple[int, Any, Any]] = []
        for item in output_logprobs:
            token_id = None
            logprob = None
            token = None
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                logprob = item[0]
                token_id = item[1]
                token = item[2] if len(item) >= 3 else None
            elif isinstance(item, dict):
                token_id = item.get("token_id")
                logprob = item.get("logprob")
                token = item.get("token")
            if token_id is None:
                continue
            try:
                token_metadata.append((int(token_id), logprob, token))
            except (TypeError, ValueError):
                continue

        if not token_metadata:
            return

        choice["token_ids"] = [token_id for token_id, _, _ in token_metadata]

        # Source SGLang's OpenAI logprob array can lag the authoritative
        # output_token_logprobs metadata. Rebuild it when lengths differ so
        # training never sees token IDs and sampled logprobs with different
        # cardinalities.
        logprobs = choice.get("logprobs")
        if not isinstance(logprobs, dict):
            return
        content = logprobs.get("content")
        if isinstance(content, list) and len(content) == len(token_metadata):
            return

        canonical_content: list[dict[str, Any]] = []
        existing_content = content if isinstance(content, list) else []
        for index, (token_id, logprob, token) in enumerate(token_metadata):
            entry = (
                dict(existing_content[index])
                if index < len(existing_content) and isinstance(existing_content[index], dict)
                else {}
            )
            entry["token_id"] = token_id
            if logprob is not None:
                entry["logprob"] = logprob
            if token is not None:
                entry["token"] = token
            canonical_content.append(entry)
        logprobs["content"] = canonical_content


class VLLMEngine(InferenceEngine):
    """vLLM via its native OpenAI-compatible server.

    ``return_token_ids`` makes vLLM emit ``response.prompt_token_ids`` and
    ``choice.token_ids``. `top_logprobs`` must be set (not None) for vLLM
    to populate ``logprobs.content[]`` given ``logprobs=True``; 0 returns just
    the sampled token's logprob, which is all training needs.
    """

    name = "vllm"

    def prepare_request(self, request: dict[str, Any]) -> dict[str, Any]:
        request = super().prepare_request(request)  # logprobs=True
        request["return_token_ids"] = True
        request.setdefault("top_logprobs", 0)
        # vLLM reads input reasoning from `reasoning`, not Polar's canonical
        # `reasoning_content`; rename it so prior turns' interleaved thinking
        # survives templating (else they render an empty `<think></think>`).
        for message in request.get("messages") or []:
            if isinstance(message, dict) and message.get("reasoning_content") is not None:
                message["reasoning"] = message.pop("reasoning_content")
        return request

    def normalize_response(self, response: dict[str, Any]) -> dict[str, Any]:
        choices = response.get("choices")
        if not isinstance(choices, list):
            return response
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            self._canonicalize_reasoning(choice.get("message"))
            self._stamp_token_ids_onto_logprobs(choice)
        return response

    @staticmethod
    def _canonicalize_reasoning(message: Any) -> None:
        """vLLM names the field ``reasoning``; Polar's canonical field is ``reasoning_content``."""
        if not isinstance(message, dict):
            return
        if message.get("reasoning_content") is None and message.get("reasoning") is not None:
            message["reasoning_content"] = message.pop("reasoning")

    @staticmethod
    def _stamp_token_ids_onto_logprobs(choice: dict[str, Any]) -> None:
        """Parity with SGLang: copy token_id onto each logprob entry.

        vLLM builds ``logprobs.content`` and ``choice.token_ids`` from the same
        ``output.token_ids``, so they align; guard on equal length regardless.
        Not load-bearing for training (which reads ``choice.token_ids`` and the
        per-entry ``logprob``) -- it keeps stored traces one shape across engines.
        """
        InferenceEngine._stamp_token_ids_onto_logprobs(choice)


class DynamoEngine(InferenceEngine):
    """Dynamo OpenAI chat plus named ``nvext`` RL response fields."""

    name = "dynamo"
    _QWEN_EOT_TOKEN_ID = 151645
    _RESPONSE_FIELDS = (
        "prompt_token_ids",
        "completion_token_ids",
        "prompt_logprobs",
        "engine_data",
    )

    def prepare_request(self, request: dict[str, Any]) -> dict[str, Any]:
        request = super().prepare_request(request)
        request.setdefault("top_logprobs", 0)
        request.setdefault("prompt_logprobs", 0)

        nvext = request.setdefault("nvext", {})
        if not isinstance(nvext, dict):
            raise ValueError("Dynamo request nvext must be an object")
        extra_fields = nvext.setdefault("extra_fields", [])
        if not isinstance(extra_fields, list):
            raise ValueError("Dynamo request nvext.extra_fields must be a list")
        for field in self._RESPONSE_FIELDS:
            if field not in extra_fields:
                extra_fields.append(field)
        return request

    def normalize_response(self, response: dict[str, Any]) -> dict[str, Any]:
        choices = response.get("choices")
        nvext = response.get("nvext")
        if not isinstance(choices, list) or not choices or not isinstance(nvext, dict):
            return response

        choice = choices[0]
        if not isinstance(choice, dict):
            return response
        prompt_token_ids = nvext.get("prompt_token_ids")
        if isinstance(prompt_token_ids, list):
            choice["input_token_ids"] = list(prompt_token_ids)
        completion_token_ids = nvext.get("completion_token_ids")
        if isinstance(completion_token_ids, list):
            choice["token_ids"] = list(completion_token_ids)
        self._stamp_token_ids_onto_logprobs(choice)
        self._require_aligned_training_signals(choice)
        return response

    @staticmethod
    def _require_aligned_training_signals(choice: dict[str, Any]) -> None:
        """Reject incomplete Dynamo token/logprob pairs before they enter a trajectory."""

        token_ids = choice.get("token_ids")
        logprobs = choice.get("logprobs")
        content = logprobs.get("content") if isinstance(logprobs, dict) else None
        if not isinstance(token_ids, list) or not isinstance(content, list):
            raise TrainingSignalAlignmentError(
                "Dynamo response is missing completion token IDs or logprobs"
            )
        finish_reason = str(choice.get("finish_reason") or "")
        qwen_terminal_suffix = (
            finish_reason in {"stop", "tool_calls", "stop_sequence", "end_turn"}
            and len(token_ids) == len(content) + 1
            and token_ids[-1] == DynamoEngine._QWEN_EOT_TOKEN_ID
        )
        if len(token_ids) != len(content) and not qwen_terminal_suffix:
            raise TrainingSignalAlignmentError(
                "Dynamo completion token/logprob length mismatch: "
                f"{len(token_ids)} != {len(content)}"
            )
        # The trajectory builder has an explicit, tested zero-loss-mask path for
        # this exact Qwen EOT suffix. Every sampled prefix token remains strict.
        for index, (token_id, entry) in enumerate(zip(token_ids, content)):
            if not isinstance(entry, dict) or entry.get("token_id") != token_id:
                raise TrainingSignalAlignmentError(
                    f"Dynamo completion token/logprob ID mismatch at index {index}"
                )
            logprob = entry.get("logprob")
            if not isinstance(logprob, (int, float)) or not math.isfinite(float(logprob)):
                raise TrainingSignalAlignmentError(
                    f"Dynamo completion logprob is not finite at index {index}"
                )

    def identity_headers(self, headers: Mapping[str, str]) -> dict[str, str]:
        return canonical_dynamo_identity_headers(headers)


_ENGINES: dict[str, type[InferenceEngine]] = {
    DynamoEngine.name: DynamoEngine,
    SGLangEngine.name: SGLangEngine,
    VLLMEngine.name: VLLMEngine,
}


def get_engine(name: str) -> InferenceEngine:
    """Return the configured inference engine strategy."""
    try:
        engine_cls = _ENGINES[name]
    except KeyError:
        supported = ", ".join(sorted(_ENGINES))
        raise ValueError(f"Unknown inference engine {name!r}; supported: {supported}") from None
    return engine_cls()
