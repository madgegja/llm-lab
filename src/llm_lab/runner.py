"""Async runner that hits an OpenAI-compatible /chat/completions endpoint."""

from __future__ import annotations

import time
from datetime import datetime, timezone

import httpx

from .models import Prompt, PromptResult, PromptSuite, RunResult

DEFAULT_TIMEOUT = 180.0
DEFAULT_MAX_TOKENS = 1024


async def run_one(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    prompt: Prompt,
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.2,
) -> PromptResult:
    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": [{"role": "user", "content": prompt.text}],
    }
    start = time.perf_counter()
    try:
        resp = await client.post(endpoint, json=payload)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000
        return PromptResult(
            id=prompt.id,
            category=prompt.category,
            latency_ms=elapsed_ms,
            tokens_out=0,
            tokens_per_sec=0.0,
            response="",
            error=f"{type(exc).__name__}: {exc}",
        )

    elapsed_ms = (time.perf_counter() - start) * 1000
    text = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {})
    tokens_out = int(usage.get("completion_tokens") or 0)
    tps = (tokens_out / (elapsed_ms / 1000)) if tokens_out and elapsed_ms > 0 else 0.0

    return PromptResult(
        id=prompt.id,
        category=prompt.category,
        latency_ms=elapsed_ms,
        tokens_out=tokens_out,
        tokens_per_sec=tps,
        response=text,
    )


async def run_suite(
    suite: PromptSuite,
    *,
    model: str,
    base_url: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.2,
    timeout: float = DEFAULT_TIMEOUT,
) -> RunResult:
    started = datetime.now(timezone.utc)
    results: list[PromptResult] = []
    async with httpx.AsyncClient(timeout=timeout) as client:
        for prompt in suite.prompts:
            result = await run_one(
                client,
                base_url,
                model,
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            results.append(result)
    return RunResult(
        model=model,
        base_url=base_url,
        suite=suite.name,
        started_at=started,
        finished_at=datetime.now(timezone.utc),
        results=results,
    )
