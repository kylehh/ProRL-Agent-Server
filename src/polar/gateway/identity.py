"""Normalize coding-agent request identity for Dynamo."""

from __future__ import annotations

from collections.abc import Mapping
import json
from uuid import UUID


def _header_values(headers: Mapping[str, str]) -> dict[str, str]:
    return {
        str(name).lower(): value
        for name, raw_value in headers.items()
        if (value := str(raw_value).strip())
    }


def canonical_dynamo_identity_headers(
    headers: Mapping[str, str], *, request: Mapping | None = None,
) -> dict[str, str]:
    """Map supported agent-native headers to Dynamo's canonical identity headers."""

    values = _header_values(headers)
    session_id = values.get("x-dynamo-session-id")
    if session_id:
        result = {"x-dynamo-session-id": session_id}
        parent_id = values.get("x-dynamo-parent-session-id")
        if parent_id and parent_id != session_id:
            result["x-dynamo-parent-session-id"] = parent_id
        return result

    mappings = (
        (
            "x-claude-code-session-id",
            "x-claude-code-agent-id",
            "x-claude-code-parent-agent-id",
            True,
        ),
        ("thread-id", None, "x-codex-parent-thread-id", False),
        ("x-session-id", None, "x-parent-session-id", False),
    )
    for root_header, child_header, parent_header, infer_parent in mappings:
        root_id = values.get(root_header)
        if not root_id:
            continue
        child_id = values.get(child_header) if child_header else None
        session_id = child_id or root_id
        parent_id = values.get(parent_header) if parent_header else None
        if parent_id == session_id or (infer_parent and session_id == root_id):
            parent_id = None
        if not parent_id and infer_parent and session_id != root_id:
            parent_id = root_id
        result = {"x-dynamo-session-id": session_id}
        if parent_id:
            result["x-dynamo-parent-session-id"] = parent_id
        return result
    # Current Claude Code sends its root session in metadata.user_id.
    metadata = request.get("metadata") if request else None
    user_id = metadata.get("user_id") if isinstance(metadata, dict) else None
    if isinstance(user_id, str):
        try:
            identity = json.loads(user_id)
        except (ValueError, TypeError):
            return {}
        session_id = identity.get("session_id") if isinstance(identity, dict) else None
        if isinstance(session_id, str):
            try:
                return {"x-dynamo-session-id": str(UUID(session_id))}
            except ValueError:
                return {}
    return {}
