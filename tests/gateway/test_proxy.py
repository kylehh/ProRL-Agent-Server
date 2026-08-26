from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from polar.gateway.engine import DynamoEngine, SGLangEngine
from polar.gateway.proxy import InferenceClient, UpstreamTransportError


def test_sglang_completion_still_uses_configured_upstream_directly() -> None:
    requests: list[tuple[str, str]] = []
    upstream_headers: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.url.host or "", request.url.path))
        upstream_headers.update(dict(request.headers))
        body = json.loads(request.content)
        assert body["return_prompt_token_ids"] is True
        assert body["return_meta_info"] is True
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "prompt_token_ids": [1, 2, 3],
                        "message": {"role": "assistant", "content": "x"},
                        "finish_reason": "stop",
                        "logprobs": {
                            "content": [{"token": "x", "logprob": -0.1, "bytes": [120]}]
                        },
                        "meta_info": {"output_token_logprobs": [[-0.1, 4, "x"]]},
                    }
                ]
            },
        )

    async def run() -> dict:
        client = InferenceClient("http://sglang:9000", SGLangEngine())
        client._client = httpx.AsyncClient(
            base_url="http://sglang:9000",
            transport=httpx.MockTransport(handler),
        )
        try:
            return await client.completion(
                {"messages": [{"role": "user", "content": "hi"}]},
                identity_headers=client.engine.identity_headers(
                    {"x-claude-code-session-id": "must-not-forward"}
                ),
            )
        finally:
            await client.close()

    response = asyncio.run(run())
    choice = response["choices"][0]

    assert requests == [("sglang", "/v1/chat/completions")]
    assert "x-dynamo-session-id" not in upstream_headers
    assert choice["input_token_ids"] == [1, 2, 3]
    assert choice["token_ids"] == [4]
    assert choice["logprobs"]["content"][0]["token_id"] == 4


def test_dynamo_completion_uses_frontend_and_strict_header_allowlist() -> None:
    requests: list[tuple[str, str]] = []
    upstream_headers: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.url.host or "", request.url.path))
        if request.url.host == "dynamo" and request.url.path == "/v1/chat/completions":
            upstream_headers.update(dict(request.headers))
            body = json.loads(request.content)
            assert body["stream"] is False
            assert body["logprobs"] is True
            assert body["top_logprobs"] == 0
            assert body["prompt_logprobs"] == 0
            assert body["nvext"]["extra_fields"] == [
                "prompt_token_ids",
                "completion_token_ids",
                "prompt_logprobs",
                "engine_data",
            ]
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "x"},
                            "finish_reason": "stop",
                            "logprobs": {
                                "content": [{"token": "x", "logprob": -0.1, "bytes": [120]}]
                            },
                        }
                    ],
                    "nvext": {
                        "prompt_token_ids": [1, 2, 3],
                        "completion_token_ids": [4],
                        "prompt_logprobs": [None, {}, {}],
                    },
                },
            )
        return httpx.Response(500, json={"error": f"unexpected {request.url}"})

    async def run() -> dict:
        client = InferenceClient("http://dynamo:8000", DynamoEngine())
        client._client = httpx.AsyncClient(
            base_url="http://dynamo:8000",
            transport=httpx.MockTransport(handler),
        )
        try:
            return await client.completion(
                {"messages": [{"role": "user", "content": "hi"}]},
                identity_headers={
                    "x-dynamo-session-id": "child-1",
                    "x-dynamo-parent-session-id": "root-1",
                    "authorization": "Bearer must-not-leak",
                    "x-arbitrary-client-header": "must-not-leak",
                },
            )
        finally:
            await client.close()

    response = asyncio.run(run())
    choice = response["choices"][0]

    assert requests == [("dynamo", "/v1/chat/completions")]
    assert upstream_headers["x-dynamo-session-id"] == "child-1"
    assert upstream_headers["x-dynamo-parent-session-id"] == "root-1"
    assert "authorization" not in upstream_headers
    assert "x-arbitrary-client-header" not in upstream_headers
    assert choice["input_token_ids"] == [1, 2, 3]
    assert choice["token_ids"] == [4]
    assert choice["logprobs"]["content"][0]["token_id"] == 4


def test_dynamo_completion_retries_one_incomplete_training_response() -> None:
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        token_ids = [4, 5]
        content = [{"token": "x", "token_id": 4, "logprob": -0.1}]
        if attempts == 2:
            content.append({"token": "y", "token_id": 5, "logprob": -0.2})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "xy"},
                        "finish_reason": "stop",
                        "logprobs": {"content": content},
                    }
                ],
                "nvext": {
                    "prompt_token_ids": [1, 2, 3],
                    "completion_token_ids": token_ids,
                },
            },
        )

    async def run() -> dict:
        client = InferenceClient("http://dynamo:8000", DynamoEngine())
        client._client = httpx.AsyncClient(
            base_url="http://dynamo:8000",
            transport=httpx.MockTransport(handler),
        )
        try:
            return await client.completion({"messages": [{"role": "user", "content": "hi"}]})
        finally:
            await client.close()

    response = asyncio.run(run())

    assert attempts == 2
    assert response["choices"][0]["token_ids"] == [4, 5]


def test_dynamo_completion_fails_after_two_incomplete_training_responses() -> None:
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "xy"},
                        "finish_reason": "stop",
                        "logprobs": {
                            "content": [{"token": "x", "token_id": 4, "logprob": -0.1}]
                        },
                    }
                ],
                "nvext": {
                    "prompt_token_ids": [1, 2, 3],
                    "completion_token_ids": [4, 5],
                },
            },
        )

    async def run() -> None:
        client = InferenceClient("http://dynamo:8000", DynamoEngine())
        client._client = httpx.AsyncClient(
            base_url="http://dynamo:8000",
            transport=httpx.MockTransport(handler),
        )
        try:
            with pytest.raises(UpstreamTransportError, match="after 2 attempts"):
                await client.completion({"messages": [{"role": "user", "content": "hi"}]})
        finally:
            await client.close()

    asyncio.run(run())
    assert attempts == 2
