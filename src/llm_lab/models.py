"""Pydantic models for prompt suites and run results."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Category = Literal["reasoning", "code", "korean", "summarization", "instruction", "general"]


class Prompt(BaseModel):
    id: str
    category: Category = "general"
    text: str
    expect: str | None = Field(None, description="Optional rubric or expected answer hint.")


class PromptSuite(BaseModel):
    name: str
    prompts: list[Prompt]


class PromptResult(BaseModel):
    id: str
    category: Category
    latency_ms: float
    tokens_out: int
    tokens_per_sec: float
    response: str
    error: str | None = None


class RunResult(BaseModel):
    model: str
    base_url: str
    suite: str
    started_at: datetime
    finished_at: datetime
    results: list[PromptResult]

    @property
    def avg_latency_ms(self) -> float:
        ok = [r for r in self.results if r.error is None]
        return sum(r.latency_ms for r in ok) / len(ok) if ok else 0.0

    @property
    def avg_tps(self) -> float:
        ok = [r for r in self.results if r.error is None and r.tokens_per_sec > 0]
        return sum(r.tokens_per_sec for r in ok) / len(ok) if ok else 0.0
