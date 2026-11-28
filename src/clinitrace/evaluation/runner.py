"""Orquestador de benchmark Software 3.0 con MLflow Tracing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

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

    def _execute_all() -> None:
        for gt in docs:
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
                doc_scores.append(score_document(gt, out))
            except Exception as exc:
                errors.append({"doc_id": gt.doc_id, "error": str(exc)})

    run_name = f"{split}_{mode}_{chosen_provider}_{model_name or 'default'}_hitl-{hitl_mode}"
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
