"""Evaluación Out-of-Distribution (OOD) sobre casos clínicos reales en español (MEDDOCAN / SPACCC).

Descarga casos del split `test` de `bigbio/meddocan` (Barcelona Supercomputing Center)
con paginación y reintentos, y compara Baseline zero-shot vs Agente LangGraph v3
registrando métricas y trazas en MLflow.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import requests
import typer
from rich.console import Console
from rich.table import Table

from clinitrace.config import PROJECT_ROOT, Settings, get_settings
from clinitrace.normalization import strip_accents
from clinitrace.pipeline.baseline import run_baseline_extraction
from clinitrace.pipeline.ingestion_graph import run_agent_ingestion
from clinitrace.schemas import RawDocument
from clinitrace.verifier import is_value_grounded

console = Console()
LAB_RX = re.compile(
    r"(hemoglobina|leucocitos|plaquetas|creatinina|glucosa|glucemia|tsh|bilirrubina|"
    r"transaminasas|ferritina|mg/dl|g/dl|u/l|ui/l|mm3|mmol/l)",
    re.IGNORECASE,
)


def _norm(s: str | None) -> str:
    if not s:
        return ""
    return re.sub(r"\s+", " ", strip_accents(s).lower()).strip()


def _matches_any(pred: str | None, gold_list: list[str]) -> bool | None:
    if not gold_list:
        return None
    if not pred:
        return False
    np = _norm(pred)
    for g in gold_list:
        ng = _norm(g)
        if not ng:
            continue
        if ng in np or np in ng:
            return True
        g_tokens = [t for t in ng.split() if len(t) >= 4]
        if g_tokens and sum(1 for t in g_tokens if t in np) / len(g_tokens) >= 0.5:
            return True
    return False


def _fetch_hf_page(offset: int, length: int = 25) -> list[dict[str, Any]]:
    url = (
        "https://datasets-server.huggingface.co/rows"
        f"?dataset=bigbio/meddocan&config=meddocan_source&split=test&offset={offset}&length={length}"
    )
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code in (429, 502, 503, 504):
                time.sleep(2 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp.json().get("rows", [])
        except Exception as exc:
            last_exc = exc
            time.sleep(2 * (attempt + 1))
    if last_exc:
        raise last_exc
    raise RuntimeError(f"No se pudo descargar página offset={offset} de bigbio/meddocan")


def fetch_meddocan_cases(cache_path: Path, target_count: int = 15) -> list[dict[str, Any]]:
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(cached) >= target_count:
            return cached

    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for offset in range(0, 225, 25):
        rows = _fetch_hf_page(offset=offset, length=25)
        if not rows:
            break
        for r in rows:
            row = r["row"]
            doc_id = row["document_id"]
            if doc_id in seen_ids:
                continue
            text = row["text"]
            lab_hits = len(LAB_RX.findall(text))
            if lab_hits < 2:
                continue
            ann = row.get("text_bound_annotations", [])
            by_type: dict[str, list[str]] = {}
            for a in ann:
                by_type.setdefault(a["type"], []).append(" ".join(a["text"]))
            seen_ids.add(doc_id)
            selected.append(
                {
                    "document_id": doc_id,
                    "text": text,
                    "lab_hits": lab_hits,
                    "hospitals": by_type.get("HOSPITAL", []),
                    "physicians": by_type.get("NOMBRE_PERSONAL_SANITARIO", []),
                    "dates": by_type.get("FECHAS", []),
                }
            )
        if len(selected) >= target_count:
            break

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8")
    return selected


def _evaluate_mode(
    mode: str,
    subset: list[dict[str, Any]],
    settings: Settings,
    provider: str,
) -> dict[str, Any]:
    hosp_hits: list[bool] = []
    phys_hits: list[bool] = []
    groundings: list[float] = []
    total_labs = 0
    total_halluc = 0
    total_findings = 0
    total_retries = 0
    total_tokens = 0
    errors = 0
    latencies: list[float] = []
    details: list[dict[str, Any]] = []

    for idx, case in enumerate(subset, start=1):
        raw = RawDocument(
            doc_id=f"meddocan_{case['document_id']}",
            filename=f"{case['document_id']}.txt",
            raw_text=case["text"],
            source_channel="manual",
        )
        t0 = time.perf_counter()
        try:
            if mode == "baseline":
                out = run_baseline_extraction(raw, settings=settings, provider=provider)
            else:
                out = run_agent_ingestion(raw, settings=settings, provider=provider, hitl_mode="off")
            latencies.append(round(time.perf_counter() - t0, 2))

            h_ok = _matches_any(out.record.provider_name, case["hospitals"])
            p_ok = _matches_any(out.record.ordering_physician, case["physicians"])
            if h_ok is not None:
                hosp_hits.append(h_ok)
            if p_ok is not None:
                phys_hits.append(p_ok)

            halluc = sum(
                1
                for item in out.record.lab_results
                if not is_value_grounded(item.value, item.value_text, case["text"])
            )
            groundings.append(out.verification.grounding_rate)
            total_labs += len(out.record.lab_results)
            total_halluc += halluc
            total_findings += len(out.record.key_findings)
            total_retries += out.retries_used
            total_tokens += out.input_tokens + out.output_tokens

            details.append(
                {
                    "doc_id": case["document_id"],
                    "category": out.record.category.value,
                    "provider": out.record.provider_name,
                    "hosp_ok": h_ok,
                    "physician": out.record.ordering_physician,
                    "phys_ok": p_ok,
                    "labs": len(out.record.lab_results),
                    "findings": len(out.record.key_findings),
                    "grounding": out.verification.grounding_rate,
                    "halluc": halluc,
                    "retries": out.retries_used,
                    "issues": [i.message for i in out.verification.issues[:3]],
                }
            )
            print(
                f"[{idx:02d}/{len(subset):02d}] {mode} | {case['document_id']} | cat={out.record.category.value} | "
                f"labs={len(out.record.lab_results)} findings={len(out.record.key_findings)} | "
                f"ground={out.verification.grounding_rate:.0%} halluc={halluc} retries={out.retries_used} | "
                f"hosp={h_ok} phys={p_ok}",
                flush=True,
            )
        except Exception as exc:
            errors += 1
            print(f"[{idx:02d}/{len(subset):02d}] {mode} | {case['document_id']} | ERROR: {exc}", flush=True)

    latencies.sort()
    p50_lat = latencies[len(latencies) // 2] if latencies else 0.0
    return {
        "n_ok": len(details),
        "errors": errors,
        "hospital_acc": round(sum(hosp_hits) / len(hosp_hits), 4) if hosp_hits else None,
        "physician_acc": round(sum(phys_hits) / len(phys_hits), 4) if phys_hits else None,
        "grounding_mean": round(sum(groundings) / len(groundings), 4) if groundings else 0.0,
        "total_labs": total_labs,
        "total_findings": total_findings,
        "total_halluc": total_halluc,
        "halluc_rate": round(total_halluc / total_labs, 4) if total_labs else 0.0,
        "total_retries": total_retries,
        "avg_tokens": round(total_tokens / len(details), 1) if details else 0.0,
        "latency_p50_s": p50_lat,
        "details": details,
    }


def run_ood(
    limit: int = typer.Option(15, help="Cantidad de casos MEDDOCAN a evaluar."),
    provider: str = typer.Option("google_genai", help="google_genai | ollama"),
    modes: str = typer.Option("baseline,agent", help="Modos separados por coma: baseline,agent"),
    enable_mlflow: bool = typer.Option(True, help="Registrar métricas y trazas en MLflow."),
) -> None:
    cache_path = PROJECT_ROOT / "data" / "external" / "meddocan_sample.json"
    cases = fetch_meddocan_cases(cache_path, target_count=limit)
    subset = cases[:limit]
    mode_list = [m.strip() for m in modes.split(",") if m.strip() in ("baseline", "agent")]
    console.print(
        f"[cyan]MEDDOCAN OOD:[/cyan] {len(cases)} casos con labs disponibles; evaluando {len(subset)} con '{provider}' ({mode_list})."
    )

    settings = get_settings()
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

    summary_rows: dict[str, dict[str, Any]] = {}
    for mode in mode_list:
        run_name = f"ood_meddocan_{mode}_{provider}_n{len(subset)}"
        if mlflow_mod is not None:
            with mlflow_mod.start_run(run_name=run_name):
                mlflow_mod.log_params(
                    {
                        "dataset": "bigbio/meddocan",
                        "split": "test_ood",
                        "mode": mode,
                        "provider": provider,
                        "n_docs": len(subset),
                    }
                )
                summary = _evaluate_mode(mode, subset, settings, provider)
                for k, v in summary.items():
                    if isinstance(v, (int, float)) and v is not None:
                        mlflow_mod.log_metric(k, float(v))
        else:
            summary = _evaluate_mode(mode, subset, settings, provider)
        summary_rows[mode] = summary

    out_path = PROJECT_ROOT / "runs" / f"ood_meddocan_{provider}_n{len(subset)}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    tbl = Table(title=f"Evaluación Out-of-Distribution MEDDOCAN (n={len(subset)}, {provider})")
    tbl.add_column("Métrica", style="cyan")
    for m in mode_list:
        tbl.add_column(m, style="green" if m == "agent" else "yellow")
    for metric in (
        "n_ok",
        "errors",
        "hospital_acc",
        "physician_acc",
        "grounding_mean",
        "total_labs",
        "total_findings",
        "total_halluc",
        "halluc_rate",
        "total_retries",
        "avg_tokens",
        "latency_p50_s",
    ):
        tbl.add_row(metric, *[str(summary_rows[m][metric]) for m in mode_list])
    console.print(tbl)


if __name__ == "__main__":
    typer.run(run_ood)
