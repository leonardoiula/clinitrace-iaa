"""Orquestador de benchmark Software 3.0 con barra de progreso Rich y MLflow Tracing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from clinitrace.config import Settings
from clinitrace.data.synthetic import load_split
from clinitrace.evaluation.metrics import DocumentScore, aggregate_scores, score_document
from clinitrace.pipeline.baseline import run_baseline_extraction
from clinitrace.pipeline.ingestion_graph import run_agent_ingestion


def run_benchmark(
    dataset_dir: Path,
    split: Literal["dev", "test"],
    mode: Literal["baseline", "agent"],
    settings: Settings,
    provider: str | None = None,
    model_name: str | None = None,
    hitl_mode: Literal["off", "simulated"] = "off",
    use_cache: bool = True,
    enable_mlflow: bool = True,
    limit: int | None = None,
    output_dir: Path | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Corre evaluación reproducible sobre dev o test y registra métricas/trazas en MLflow."""
    docs = load_split(dataset_dir, split)
    if limit is not None:
        docs = docs[:limit]

    chosen_provider = provider or settings.llm_provider
    mlflow_mod = None
    if enable_mlflow:
        try:
            import mlflow

            mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
            mlflow.set_experiment(settings.mlflow_experiment_name)
            try:
                mlflow.langchain.autolog()
            except Exception:
                pass
            mlflow_mod = mlflow
        except Exception:
            mlflow_mod = None

    doc_scores: list[DocumentScore] = []
    errors: list[dict[str, str]] = []
    run_name = f"{split}_{mode}_{chosen_provider}_{model_name or 'default'}_hitl-{hitl_mode}"

    def _execute_all() -> None:
        progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]{task.description}"),
            BarColumn(bar_width=28),
            MofNCompleteColumn(),
            TextColumn("[green]{task.fields[status]}"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            disable=not show_progress,
        )
        with progress:
            task_id = progress.add_task(
                f"{mode}:{chosen_provider} ({split})",
                total=len(docs),
                status="iniciando...",
            )
            for idx, gt in enumerate(docs, start=1):
                progress.update(
                    task_id,
                    status=f"doc={gt.doc_id} | ok={len(doc_scores)} err={len(errors)}",
                )
                try:
                    if mode == "baseline":
                        out = run_baseline_extraction(
                            raw_doc=gt.raw_document,
                            settings=settings,
                            provider=chosen_provider,
                            model_name=model_name,
                            use_cache=use_cache,
                        )
                    else:
                        out = run_agent_ingestion(
                            raw_doc=gt.raw_document,
                            settings=settings,
                            provider=chosen_provider,
                            model_name=model_name,
                            hitl_mode=hitl_mode,
                            simulated_user_context=gt.simulated_user_context,
                            use_cache=use_cache,
                        )
                    sc = score_document(gt, out)
                    doc_scores.append(sc)
                    running_avg = sum(s.weighted_score for s in doc_scores) / len(doc_scores)
                    progress.update(
                        task_id,
                        advance=1,
                        status=f"último={gt.doc_id} ({sc.weighted_score:.2f}) | avg={running_avg:.3f} | err={len(errors)}",
                    )
                except Exception as exc:
                    errors.append({"doc_id": gt.doc_id, "error": str(exc)})
                    progress.update(
                        task_id,
                        advance=1,
                        status=f"ERR {gt.doc_id} | ok={len(doc_scores)} err={len(errors)}",
                    )
                # Flush periódico de progreso para logs no-TTY (CI / background tasks)
                if not progress.console.is_terminal:
                    avg_txt = (
                        f"{sum(s.weighted_score for s in doc_scores) / len(doc_scores):.3f}"
                        if doc_scores
                        else "N/A"
                    )
                    print(
                        f"[{idx:02d}/{len(docs):02d}] {mode}:{chosen_provider} | {gt.doc_id} | "
                        f"ok={len(doc_scores)} err={len(errors)} avg_score={avg_txt}",
                        flush=True,
                    )

    if mlflow_mod is not None:
        with mlflow_mod.start_run(run_name=run_name):
            mlflow_mod.log_params(
                {
                    "split": split,
                    "mode": mode,
                    "provider": chosen_provider,
                    "model_name": model_name or "default",
                    "hitl_mode": hitl_mode,
                    "n_docs": len(docs),
                    "use_cache": use_cache,
                }
            )
            _execute_all()
            summary = aggregate_scores(doc_scores)
            summary["errors_count"] = len(errors)
            for k, v in summary.items():
                if isinstance(v, (int, float)) and v is not None:
                    mlflow_mod.log_metric(k, float(v))
    else:
        _execute_all()
        summary = aggregate_scores(doc_scores)
        summary["errors_count"] = len(errors)

    payload = {
        "run_name": run_name,
        "summary": summary,
        "errors": errors,
        "per_document": [s.model_dump() for s in doc_scores],
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / f"{run_name}.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return payload
