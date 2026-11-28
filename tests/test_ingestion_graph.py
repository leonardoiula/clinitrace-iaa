"""Tests de integración del grafo LangGraph, HITL interrupt/resume y comparación vs baseline."""

from __future__ import annotations

from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from clinitrace.config import Settings
from clinitrace.data.synthetic import generate_and_save_dataset, load_split
from clinitrace.evaluation.runner import run_benchmark
from clinitrace.pipeline.ingestion_graph import build_ingestion_graph, run_agent_ingestion
from clinitrace.storage import ClinicalStore


def test_agent_beats_baseline_on_mock_dev_split(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    generate_and_save_dataset(output_dir=ds_dir, seed=42, render_pdfs=False)
    settings = Settings(CLINITRACE_LLM_PROVIDER="mock", CLINITRACE_CACHE_DIR=tmp_path / "cache")

    base_res = run_benchmark(
        dataset_dir=ds_dir,
        split="dev",
        mode="baseline",
        settings=settings,
        provider="mock",
        enable_mlflow=False,
    )
    agent_res = run_benchmark(
        dataset_dir=ds_dir,
        split="dev",
        mode="agent",
        settings=settings,
        provider="mock",
        hitl_mode="off",
        enable_mlflow=False,
    )

    assert base_res["summary"]["errors_count"] == 0
    assert agent_res["summary"]["errors_count"] == 0
    assert agent_res["summary"]["weighted_score_mean"] > base_res["summary"]["weighted_score_mean"]
    assert agent_res["summary"]["resolved_rate"] > base_res["summary"]["resolved_rate"]


def test_langgraph_hitl_interrupt_and_resume(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    generate_and_save_dataset(output_dir=ds_dir, seed=42, render_pdfs=False)
    dev_docs = load_split(ds_dir, "dev")
    missing_doc = next(d for d in dev_docs if d.has_missing_metadata and d.simulated_user_context)

    settings = Settings(CLINITRACE_LLM_PROVIDER="mock", CLINITRACE_CACHE_DIR=tmp_path / "cache")
    store = ClinicalStore(tmp_path / "clinical.db")
    graph = build_ingestion_graph(
        settings=settings,
        provider="mock",
        store=store,
        checkpointer=InMemorySaver(),
    )

    config = {"configurable": {"thread_id": "hitl-test-1"}}
    first = graph.invoke(
        {
            "raw_doc": missing_doc.raw_document,
            "hitl_mode": "interactive",
            "input_tokens": 0,
            "output_tokens": 0,
            "trace_events": [],
        },
        config=config,
    )
    # Debe pausar por interrupt() antes de persistir
    assert "__interrupt__" in first
    assert len(store.search_documents()) == 0

    # Reanudar con la respuesta conversacional del paciente
    resumed = graph.invoke(Command(resume=missing_doc.simulated_user_context), config=config)
    assert resumed["hitl_applied"] is True
    assert resumed["record"].ordering_physician is not None
    assert len(store.search_documents()) == 1


def test_agent_persists_to_sqlite_idempotently(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    generate_and_save_dataset(output_dir=ds_dir, seed=42, render_pdfs=False)
    dev_docs = load_split(ds_dir, "dev")
    settings = Settings(CLINITRACE_LLM_PROVIDER="mock", CLINITRACE_CACHE_DIR=tmp_path / "cache")
    store = ClinicalStore(tmp_path / "clinical.db")

    for gt in dev_docs[:5]:
        run_agent_ingestion(gt.raw_document, settings=settings, provider="mock", store=store)
    count_first = len(store.search_documents())
    for gt in dev_docs[:5]:
        run_agent_ingestion(gt.raw_document, settings=settings, provider="mock", store=store)
    count_second = len(store.search_documents())

    assert count_first == count_second
    assert count_first > 0
