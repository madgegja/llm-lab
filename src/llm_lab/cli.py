"""Typer CLI for llm-lab."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from .models import PromptSuite, RunResult
from .runner import run_suite

app = typer.Typer(help="Benchmark local LLMs over OpenAI-compatible endpoints.")
console = Console()


def _load_suite(path: Path) -> PromptSuite:
    data = json.loads(path.read_text(encoding="utf-8"))
    return PromptSuite.model_validate(data)


def _slug(model: str) -> str:
    return model.replace("/", "_").replace(":", "_")


@app.command()
def run(
    model: str = typer.Option(..., "--model", "-m", help="Model name passed to the endpoint."),
    base_url: str = typer.Option(
        "http://172.24.0.1:4000/v1",
        "--base-url",
        "-u",
        help="OpenAI-compatible base URL (must end with /v1).",
    ),
    suite_path: Path = typer.Option(
        Path("prompts/default.json"), "--suite", "-s", help="Path to prompt suite JSON."
    ),
    out_dir: Path = typer.Option(
        Path("runs"), "--out", "-o", help="Directory to save run JSON."
    ),
    max_tokens: int = typer.Option(1024, "--max-tokens", help="max_tokens per request."),
    temperature: float = typer.Option(0.2, "--temperature", help="Sampling temperature."),
) -> None:
    """Run a prompt suite against one model and save results."""
    suite = _load_suite(suite_path)
    console.print(
        f"[bold]Running suite '{suite.name}' ({len(suite.prompts)} prompts) "
        f"against [cyan]{model}[/cyan] @ {base_url}[/bold]"
    )

    result: RunResult = asyncio.run(
        run_suite(
            suite,
            model=model,
            base_url=base_url,
            max_tokens=max_tokens,
            temperature=temperature,
        )
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = out_dir / f"{stamp}-{_slug(model)}.json"
    out_path.write_text(
        json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    ok = sum(1 for r in result.results if r.error is None)
    console.print(
        f"\n[green]✓[/green] {ok}/{len(result.results)} ok  "
        f"avg_latency={result.avg_latency_ms:.0f}ms  avg_tps={result.avg_tps:.1f}"
    )
    console.print(f"[dim]Saved → {out_path}[/dim]")


@app.command()
def compare(
    run_files: list[Path] = typer.Argument(..., help="Two or more run JSON files."),
) -> None:
    """Side-by-side comparison of multiple runs over the same suite."""
    if len(run_files) < 2:
        console.print("[red]Need at least 2 run files.[/red]")
        raise typer.Exit(code=1)

    runs: list[RunResult] = []
    for path in run_files:
        runs.append(RunResult.model_validate(json.loads(path.read_text(encoding="utf-8"))))

    suite_names = {r.suite for r in runs}
    if len(suite_names) > 1:
        console.print(f"[yellow]Warning: runs span multiple suites: {suite_names}[/yellow]")

    summary = Table(title="Run summary", show_header=True, header_style="bold")
    summary.add_column("Model", style="cyan")
    summary.add_column("Suite")
    summary.add_column("OK / Total", justify="right")
    summary.add_column("Avg latency (ms)", justify="right")
    summary.add_column("Avg tok/s", justify="right", style="green")
    for r in runs:
        ok = sum(1 for x in r.results if x.error is None)
        summary.add_row(
            r.model,
            r.suite,
            f"{ok}/{len(r.results)}",
            f"{r.avg_latency_ms:.0f}",
            f"{r.avg_tps:.1f}",
        )
    console.print(summary)

    # Per-prompt latency comparison
    by_id: dict[str, dict[str, str]] = {}
    for r in runs:
        for pr in r.results:
            by_id.setdefault(pr.id, {})[r.model] = (
                f"{pr.latency_ms:.0f}ms"
                if pr.error is None
                else f"[red]ERR[/red]"
            )

    perprompt = Table(title="Per-prompt latency", show_header=True, header_style="bold")
    perprompt.add_column("Prompt", style="cyan")
    for r in runs:
        perprompt.add_column(r.model, justify="right")
    for pid, row in by_id.items():
        perprompt.add_row(pid, *(row.get(r.model, "—") for r in runs))
    console.print(perprompt)

    console.print(
        "\n[dim]Tip: open the JSON files to compare full responses side by side.[/dim]"
    )


@app.command()
def show(run_file: Path = typer.Argument(...)) -> None:
    """Print one run's responses for human inspection."""
    r = RunResult.model_validate(json.loads(run_file.read_text(encoding="utf-8")))
    console.print(f"[bold]Run:[/bold] {r.model} · {r.suite} · {r.started_at.isoformat()}")
    for pr in r.results:
        console.rule(f"[cyan]{pr.id}[/cyan]  ({pr.category})  {pr.latency_ms:.0f}ms · {pr.tokens_out} tok")
        if pr.error:
            console.print(f"[red]ERROR: {pr.error}[/red]")
        else:
            console.print(pr.response)


@app.command()
def version() -> None:
    from . import __version__
    console.print(f"llm-lab {__version__}")


if __name__ == "__main__":
    app()
