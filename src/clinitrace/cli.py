"""Interfaz de línea de comandos de CliniTrace."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import typer
from rich.console import Console
from rich.table import Table

from clinitrace.config import get_settings
from clinitrace.data.synthetic import audit_dataset, generate_and_save_dataset, load_split
from clinitrace.evaluation.runner import run_benchmark

app = typer.Typer(help="CliniTrace: sistema agéntico Software 3.0 de historia clínica longitudinal.")
console = Console()


@app.command("generate-dataset")
def cmd_generate_dataset(
    output_dir: Path = typer.Option(
        Path("data/synthetic"), help="Directorio donde guardar dev.jsonl, test.jsonl y PDFs."
    ),
    seed: int = typer.Option(42, help="Semilla aleatoria reproducible."),
    render_pdfs: bool = typer.Option(True, help="Generar archivos PDF reales con reportlab."),
) -> None:
    """Genera el dataset sintético argentino (dev=30, test=40) y su auditoría."""
    report = generate_and_save_dataset(output_dir=output_dir, seed=seed, render_pdfs=render_pdfs)
    console.print(f"[green]Dataset generado en {output_dir}[/green]")
    console.print_json(json.dumps(report, ensure_ascii=False))


@app.command("audit-dataset")
def cmd_audit_dataset(
    dataset_dir: Path = typer.Option(Path("data/synthetic"), help="Directorio del dataset."),
) -> None:
    """Muestra la auditoría de balance, diversidad y no-solapamiento dev/test."""
    docs = load_split(dataset_dir, "dev") + load_split(dataset_dir, "test")
    report = audit_dataset(docs)

    table = Table(title="Auditoría del Generador Sintético CliniTrace")
    table.add_column("Métrica", style="cyan")
    table.add_column("Valor", style="magenta")
    for k, v in report.items():
        table.add_row(k, json.dumps(v, ensure_ascii=False))
    console.print(table)


@app.command("eval")
def cmd_eval(
    split: Literal["dev", "test"] = typer.Option("dev", help="Partición a evaluar (dev o test)."),
    mode: Literal["baseline", "agent"] = typer.Option("agent", help="baseline o agent."),
    provider: str | None = typer.Option(
        None, help="Proveedor LLM: google_genai | ollama | mock (default: .env)."
    ),
    model: str | None = typer.Option(None, help="Nombre exacto del modelo."),
    hitl: Literal["off", "simulated"] = typer.Option(
        "off", help="Política HITL durante evaluación (off o simulated)."
    ),
    dataset_dir: Path = typer.Option(Path("data/synthetic"), help="Directorio del dataset."),
    output_dir: Path = typer.Option(Path("runs"), help="Directorio donde guardar reporte JSON."),
    limit: int | None = typer.Option(None, help="Limitar cantidad de documentos (para pruebas)."),
    no_cache: bool = typer.Option(False, help="Desactivar caché en disco."),
    no_mlflow: bool = typer.Option(False, help="Desactivar registro en MLflow."),
) -> None:
    """Ejecuta el benchmark Software 3.0 con scoring field-wise ponderado y MLflow."""
    settings = get_settings()
    result = run_benchmark(
        dataset_dir=dataset_dir,
        split=split,
        mode=mode,
        settings=settings,
        provider=provider,
        model_name=model,
        hitl_mode=hitl,
        use_cache=not no_cache,
        enable_mlflow=not no_mlflow,
        limit=limit,
        output_dir=output_dir,
    )
    table = Table(title=f"Benchmark CliniTrace — {result['run_name']}")
    table.add_column("Métrica", style="cyan")
    table.add_column("Valor", style="green")
    for k, v in result["summary"].items():
        table.add_row(k, str(v))
    console.print(table)
    if result["errors"]:
        console.print(f"[red]Errores ({len(result['errors'])}):[/red]", result["errors"][:3])


if __name__ == "__main__":
    app()
