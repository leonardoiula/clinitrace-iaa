"""Interfaz de línea de comandos de CliniTrace."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import typer
from rich.console import Console
from rich.table import Table

from clinitrace.agent.clinical_agent import ask_clinical_agent
from clinitrace.config import PROJECT_ROOT, get_settings
from clinitrace.data.pdf_loader import load_raw_document
from clinitrace.data.synthetic import audit_dataset, generate_and_save_dataset, load_split
from clinitrace.evaluation.runner import run_benchmark
from clinitrace.pipeline.ingestion_graph import run_agent_ingestion
from clinitrace.storage import ClinicalStore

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


@app.command("ingest")
def cmd_ingest(
    file_path: Path = typer.Argument(..., help="Archivo .pdf o .txt a ingestar en SQLite."),
    provider: str | None = typer.Option(None, help="google_genai | ollama | mock"),
    model: str | None = typer.Option(None, help="Modelo a usar."),
) -> None:
    """Ingesta un documento clínico local en la Historia Clínica SQLite."""
    settings = get_settings()
    db_path = settings.db_path if settings.db_path.is_absolute() else (PROJECT_ROOT / settings.db_path)
    store = ClinicalStore(db_path)
    raw_doc = load_raw_document(file_path)
    out = run_agent_ingestion(
        raw_doc=raw_doc,
        settings=settings,
        provider=provider,
        model_name=model,
        store=store,
        hitl_mode="off",
    )
    console.print(f"[green]Ingestado:[/green] {out.doc_id} ({out.record.category.value})")
    console.print(
        f"Grounding: {out.verification.grounding_rate:.0%} | Reintentos: {out.retries_used} | "
        f"HITL sugerido: {out.verification.needs_hitl}"
    )
    console.print_json(out.record.model_dump_json())


@app.command("ask")
def cmd_ask(
    query: str = typer.Argument(..., help="Pregunta longitudinal o pedido de ficha pre-consulta."),
    provider: str | None = typer.Option(None, help="google_genai | ollama | mock"),
    model: str | None = typer.Option(None, help="Modelo a usar."),
) -> None:
    """Consulta el Agente Longitudinal sobre la Historia Clínica SQLite."""
    settings = get_settings()
    db_path = settings.db_path if settings.db_path.is_absolute() else (PROJECT_ROOT / settings.db_path)
    store = ClinicalStore(db_path)
    res = ask_clinical_agent(
        query=query,
        settings=settings,
        store=store,
        provider=provider,
        model_name=model,
    )
    console.print(res["answer"])


if __name__ == "__main__":
    app()
