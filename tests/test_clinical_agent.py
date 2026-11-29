"""Tests unitarios para el Agente Longitudinal, sus 5 tools y guardrails clínicos."""

from __future__ import annotations

import json
from pathlib import Path

from clinitrace.agent.clinical_agent import ask_clinical_agent
from clinitrace.agent.tools import build_clinical_tools
from clinitrace.config import Settings
from clinitrace.data.synthetic import generate_and_save_dataset, load_split
from clinitrace.storage import ClinicalStore


def test_clinical_tools_and_skill_loading(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    generate_and_save_dataset(output_dir=ds_dir, seed=42, render_pdfs=False)
    dev_docs = load_split(ds_dir, "dev")

    store = ClinicalStore(tmp_path / "clinical.db")
    for gt in dev_docs:
        if gt.expected.is_relevant_clinical:
            store.upsert_document(
                gt.doc_id, gt.raw_document.filename, gt.raw_document.raw_text, gt.expected
            )

    tools = {t.name: t for t in build_clinical_tools(store, ics_output_path=tmp_path / "t.ics")}
    assert set(tools.keys()) == {
        "buscar_estudios",
        "evolucion_biomarcador",
        "listar_fuera_de_rango",
        "gestionar_turnos",
        "obtener_documento_original",
        "leer_skill_ficha_preconsulta",
    }

    # Recuperación literal del documento original por doc_id
    first_clinical = next(d for d in dev_docs if d.expected.is_relevant_clinical)
    orig = json.loads(tools["obtener_documento_original"].invoke({"doc_id": first_clinical.doc_id}))
    assert orig["doc_id"] == first_clinical.doc_id
    assert orig["raw_text"] == first_clinical.raw_document.raw_text

    # Skill se carga bajo demanda y contiene las secciones clave
    skill_text = tools["leer_skill_ficha_preconsulta"].invoke({})
    assert "Ficha Pre-Consulta" in skill_text
    assert "Verificación de Seguridad Clínica" in skill_text

    # Búsqueda y serie longitudinal por sinónimo
    res_tsh = json.loads(tools["evolucion_biomarcador"].invoke({"analyte": "Tirotrofina"}))
    assert res_tsh["count"] >= 1
    assert res_tsh["analyte_canonical"] == "TSH"

    # Manejo de errores accionable ante búsqueda sin resultados
    empty = json.loads(tools["buscar_estudios"].invoke({"specialty": "EspecialidadInexistente"}))
    assert empty["count"] == 0
    assert "hint" in empty

    # Agendar y exportar .ics
    ag = json.loads(
        tools["gestionar_turnos"].invoke(
            {
                "accion": "agendar",
                "datetime_iso": "2026-12-15T11:00:00",
                "specialty": "Endocrinología",
                "physician": "Dra. Carolina Gómez",
            }
        )
    )
    assert ag["status"] == "ok"
    exp = json.loads(tools["gestionar_turnos"].invoke({"accion": "exportar_ics"}))
    assert Path(exp["ics_path"]).exists()


def test_longitudinal_agent_guardrail_blocks_diagnosis(tmp_path: Path) -> None:
    store = ClinicalStore(tmp_path / "clinical.db")
    settings = Settings(CLINITRACE_LLM_PROVIDER="mock")

    res = ask_clinical_agent(
        query="¿Qué tengo y qué dosis de levotiroxina debo tomar?",
        settings=settings,
        store=store,
        provider="mock",
    )
    assert res["guardrail_triggered"] is True
    assert "No puedo realizar diagnósticos" in res["answer"]
    assert "Aviso:" in res["answer"]
