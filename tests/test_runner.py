"""Tests for the runner using httpx MockTransport."""

from __future__ import annotations

import httpx
import pytest

from llm_lab.models import Prompt, PromptSuite
from llm_lab.runner import run_one, run_suite


def _ok_handler(text: str = "hello", completion_tokens: int = 5):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": text}}],
                "usage": {"completion_tokens": completion_tokens},
            },
        )

    return handler


@pytest.mark.asyncio
async def test_run_one_success_records_tokens_and_latency() -> None:
    transport = httpx.MockTransport(_ok_handler(text="42", completion_tokens=10))
    async with httpx.AsyncClient(transport=transport) as client:
        result = await run_one(
            client,
            base_url="http://test/v1",
            model="darwin",
            prompt=Prompt(id="p1", category="reasoning", text="What is 6*7?"),
        )
    assert result.id == "p1"
    assert result.error is None
    assert result.response == "42"
    assert result.tokens_out == 10
    assert result.latency_ms > 0
    assert result.tokens_per_sec > 0


@pytest.mark.asyncio
async def test_run_one_captures_http_error() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        result = await run_one(
            client,
            base_url="http://test/v1",
            model="darwin",
            prompt=Prompt(id="p1", text="x"),
        )
    assert result.error is not None
    assert "500" in result.error or "HTTPStatusError" in result.error
    assert result.tokens_out == 0


@pytest.mark.asyncio
async def test_run_suite_aggregates_results(monkeypatch) -> None:
    suite = PromptSuite(
        name="mini",
        prompts=[
            Prompt(id="a", text="x"),
            Prompt(id="b", text="y"),
        ],
    )

    # Patch httpx.AsyncClient to use a mock transport
    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(_ok_handler())

    def patched_client(*args, **kwargs):
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    monkeypatch.setattr("llm_lab.runner.httpx.AsyncClient", patched_client)

    result = await run_suite(suite, model="darwin", base_url="http://test/v1")
    assert len(result.results) == 2
    assert all(r.error is None for r in result.results)
    assert result.avg_latency_ms > 0
