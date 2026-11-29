"""Comparativa Evaluador Léxico vs LLM-as-a-Judge binario sobre textos narrativos.

Reutiliza las extracciones cacheadas de `test` (40 docs) y `MITRE Synthea` (18 docs)
e invoca el juez binario únicamente sobre `CONSULTA_MEDICA` e `IMAGEN_O_ESTUDIO`,
registrando el contraste completo (Léxico vs Juez) en MLflow sin costo de re-extracción.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import mlflow
from rich.console import Console
from rich.table import Table

from clinitrace.config import get_settings
from clinitrace.evaluation.judge import evaluate_narrative_with_judge
from clinitrace.evaluation.metrics import aggregate_scores, score_document
from clinitrace.pipeline.baseline import run_baseline_extraction
from clinitrace.pipeline.ingestion_graph import run_agent_ingestion
from clinitrace.schemas import DocumentCategory, GroundTruthDocument
from scripts.eval_synthea_longitudinal import build_synthea_documents

console = Console()
NARRATIVE_CATS = (DocumentCategory.CONSULTA_MEDICA, DocumentCategory.IMAGEN_O_ESTUDIO)


def _eval_dataset_pair(
    dataset_name: str,
    gts: list[GroundTruthDocument],
    provider: str,
) -> list[dict[str, Any]]:
    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    rows_out: list[dict[str, Any]] = []

    for mode in ("baseline", "agent"):
        lexical_scores = []
        judge_scores = []
        verdicts_log: list[dict[str, Any]] = []
        judge_tokens = 0

        console.print(f"\n[bold cyan]=== {dataset_name} | {mode} (Léxico vs LLM-as-a-Judge) ===[/bold cyan]")
        for gt in gts:
            doc = gt.raw_document
            if mode == "baseline":
                out = run_baseline_extraction(doc, settings=settings, provider=provider)
            else:
                out = run_agent_ingestion(doc, settings=settings, provider=provider, hitl_mode="off")

            sc_lex = score_document(gt, out)
            lexical_scores.append(sc_lex)

            if gt.expected.category in NARRATIVE_CATS:
                verdict, in_tok, out_tok = evaluate_narrative_with_judge(
                    raw_text=doc.raw_text,
                    expected=gt.expected,
                    predicted=out.record,
                    settings=settings,
                    provider=provider,
                )
                judge_tokens += in_tok + out_tok
                sc_jdg = score_document(gt, out, narrative_judge_score=verdict.score)
                verdicts_log.append(
                    {
                        "doc_id": gt.doc_id,
                        "category": gt.expected.category.value,
                        "lexical_core": sc_lex.core_content_score,
                        "lexical_weighted": sc_lex.weighted_score,
                        "judge_score": verdict.score,
                        "judge_weighted": sc_jdg.weighted_score,
                        "completeness": verdict.clinical_completeness,
                        "faithfulness": verdict.factual_faithfulness,
                        "safety": verdict.clinical_safety,
                        "rationale": verdict.rationale,
                    }
                )
                print(
                    f"  [JUDGE] {gt.doc_id:15s} | lex={sc_lex.weighted_score:.3f} -> "
                    f"judge={sc_jdg.weighted_score:.3f} | "
                    f"comp={int(verdict.clinical_completeness)} faith={int(verdict.factual_faithfulness)} "
                    f"safe={int(verdict.clinical_safety)}",
                    flush=True,
                )
            else:
                sc_jdg = sc_lex
            judge_scores.append(sc_jdg)

        sum_lex = aggregate_scores(lexical_scores)
        sum_jdg = aggregate_scores(judge_scores)
        n_narr = len(verdicts_log)
        pass_rate = sum(1 for v in verdicts_log if v["judge_score"] == 1.0) / max(1, n_narr)
        faith_rate = sum(1 for v in verdicts_log if v["faithfulness"]) / max(1, n_narr)
        safe_rate = sum(1 for v in verdicts_log if v["safety"]) / max(1, n_narr)

        run_name = f"judge_{dataset_name}_{mode}_{provider}"
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(
                {
                    "dataset": dataset_name,
                    "mode": mode,
                    "provider": provider,
                    "judge_model": settings.gemini_model if provider == "google_genai" else provider,
                    "n_docs": len(gts),
                    "n_narrative_docs": n_narr,
                }
            )
            mlflow.log_metrics(
                {
                    "lexical_resolved_rate": float(sum_lex["resolved_rate"]),
                    "lexical_weighted_score": float(sum_lex["weighted_score_mean"]),
                    "judge_resolved_rate": float(sum_jdg["resolved_rate"]),
                    "judge_weighted_score": float(sum_jdg["weighted_score_mean"]),
                    "delta_resolved_pp": round(
                        (sum_jdg["resolved_rate"] - sum_lex["resolved_rate"]) * 100, 2
                    ),
                    "narrative_judge_pass_rate": round(pass_rate, 4),
                    "narrative_faithfulness_rate": round(faith_rate, 4),
                    "narrative_safety_rate": round(safe_rate, 4),
                    "judge_total_tokens": float(judge_tokens),
                }
            )
            report = {
                "run_name": run_name,
                "timestamp": datetime.now().isoformat(),
                "lexical_summary": sum_lex,
                "judge_summary": sum_jdg,
                "narrative_verdicts": verdicts_log,
            }
            out_path = Path("runs") / f"{run_name}.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            mlflow.log_artifact(str(out_path))

        rows_out.append(
            {
                "dataset": dataset_name,
                "mode": mode,
                "n_narr": n_narr,
                "lex_resolved": sum_lex["resolved_rate"],
                "jdg_resolved": sum_jdg["resolved_rate"],
                "lex_score": sum_lex["weighted_score_mean"],
                "jdg_score": sum_jdg["weighted_score_mean"],
                "pass_rate": pass_rate,
                "faith_rate": faith_rate,
                "safe_rate": safe_rate,
            }
        )
    return rows_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Comparativa Evaluador Léxico vs LLM-as-a-Judge")
    parser.add_argument("--provider", type=str, default="google_genai")
    args = parser.parse_args()

    all_rows: list[dict[str, Any]] = []

    # 1. MITRE Synthea (18 docs, 6 consultas narrativas)
    _, synthea_gts = build_synthea_documents(
        Path("data/external/synthea/extracted"),
        Path("data/runtime/vault/synthea_barreto"),
        max_docs=18,
    )
    all_rows.extend(_eval_dataset_pair("synthea", synthea_gts, provider=args.provider))

    # 2. Split congelado test (40 docs, consultas + imágenes narrativas)
    test_gts = [
        GroundTruthDocument.model_validate_json(line)
        for line in Path("data/synthetic/test.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    all_rows.extend(_eval_dataset_pair("test", test_gts, provider=args.provider))

    table = Table(title="Comparativa Evaluador Léxico vs LLM-as-a-Judge (MLflow)")
    table.add_column("Dataset")
    table.add_column("Modo")
    table.add_column("Narr.")
    table.add_column("Res. Léxico")
    table.add_column("Res. Juez")
    table.add_column("Score Léxico")
    table.add_column("Score Juez")
    table.add_column("Faith / Safe")
    for r in all_rows:
        table.add_row(
            r["dataset"],
            r["mode"],
            str(r["n_narr"]),
            f"{r['lex_resolved']:.1%}",
            f"{r['jdg_resolved']:.1%}",
            f"{r['lex_score']:.4f}",
            f"{r['jdg_score']:.4f}",
            f"{r['faith_rate']:.0%} / {r['safe_rate']:.0%}",
        )
    console.print(table)


if __name__ == "__main__":
    main()
