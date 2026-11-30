# Changelog

Todos los cambios relevantes del proyecto se registran aquí.

## [0.5.2] - 2026-11-30
### Added & Improved
- **MEDDOCAN OOD escalado a `n=30` (Local GPU vs API Cloud en MLflow):** evaluación comparativa 3-way sobre 30 casos clínicos reales en español (`bigbio/meddocan`): Agente Gemini (`30/30`, `202` analitos +39.3%, `0.50%` alucinación = -92.8% vs Baseline `6.90%`) y **Agente Local GPU (`Ollama qwen2.5:7b` RX 580, `\$0.00`)** (`30/30`, `154` analitos, `97.28%` grounding, `4.55%` alucinación, superando al Baseline cloud también en OOD real).
- **Resiliencia Ollama en textos largos (`src/clinitrace/llm.py`):** ajuste a `timeout=180s` y `max_retries=0` tras diagnosticar cortes en informes de ~3.100 tokens en RX 580 (`30/30` sin errores).
- **Benchmark 4 (Agente Longitudinal ReAct) sobre paciente externo Synthea (`scripts/eval_longitudinal_agent.py --patient-id synthea_barreto`):** **`5/5` (`100%`) escenarios OK** sobre 10 años de historial real externo (`2017–2026`), orquestando las **6 tools completas** (Skill `ficha-preconsulta` + `obtener_documento_original`, `eGFR`, `.ics` y guardrail con `0` violaciones).
- **Documentación y Defensa:** agregado diagrama Mermaid vertical del Flujo 2 + Gradiente Agéntico en `INFORME_TECNICO_CLINITRACE.md`, guía ejecutiva `docs/GUIA_ESTADO_ACTUAL_CLINITRACE.md`, Q13–Q14 en `docs/guia_defensa_oral.md` y Slide 8 actualizada en `Presentacion_TP_IAA_CliniTrace.pptx`.

## [0.5.1] - 2026-11-29
### Added
- **LLM-as-a-Judge binario para textos narrativos (`src/clinitrace/evaluation/judge.py`, `scripts/eval_narrative_judge.py`):** rúbrica binaria ciega (`clinical_completeness`, `factual_faithfulness`, `clinical_safety`) con `cohen_kappa()` y caché en disco, comparada contra el evaluador léxico en MLflow sobre Synthea (`77.8% -> 100.0%`, `0.9583`) y `test` (`test_cons_028/031: 0.790 -> 1.000`, `0.9838`), manteniendo `100%` fidelidad y seguridad.
- **Benchmark externo multi-año MITRE Synthea (`scripts/eval_synthea_longitudinal.py`):** 18 encuentros reales (2017–2026, 144 mediciones LOINC con Ground Truth exacto) de un paciente crónico evaluados en MLflow (`synthea_v0_before_loinc_*` vs `synthea_v1_after_loinc_*`).
- **Normalización bilingüe LOINC/UCUM (`src/clinitrace/normalization.py`):** alias LOINC en inglés/español (`eGFR`, `Urea nitrogen`, `Chloride`, electrolitos, `Glucosuria`) + unidades UCUM (`10*3/uL`, `mL/min/{1.73_m2}`, `mmol/L`, `pH`) + corrección Unicode micro (`µ`/`μ` → `u`). En Synthea: **Lab F1 `0.677/0.823 -> 1.000`**, **Canonical Match `100%` (`144/144`)**, **Unit Match `100%`**, **`0.00%` alucinaciones**.
- **Segundo perfil multi-paciente en vivo:** `José Luis Barreto (MITRE Synthea)` (`patient_id="synthea_barreto"`, 18 docs 2017–2026, 10 biomarcadores, 37 alertas, 2 turnos y vault original) cargado en `data/runtime/clinitrace.db`.
- **Tests (`tests/test_normalization.py`, `tests/test_judge.py`):** 25 nuevos casos unitarios (`41/41` tests pasando).

## [0.5.0] - 2026-11-29
### Added
- **Informe Técnico Integral** (`docs/INFORME_TECNICO_CLINITRACE.md`) explicando el proyecto, la construcción del agente y los 3 benchmarks (`test` sintético, MEDDOCAN OOD y Longitudinal ReAct).
- **Soporte multi-paciente estricto (`patient_id`)** en SQLite, tools y Streamlit, con perfil activo visible, test de aislamiento (`15/15` tests) y guardrail HITL de cruce de paciente.
- **Trazabilidad total al archivo original:** vault persistente (`data/runtime/vault/<patient_id>/`), `source_path` en SQLite, 6ta tool `obtener_documento_original(doc_id)`, Skill `ficha-preconsulta` de 6 secciones y visor lado a lado en Streamlit (clic directo en tabla + documentos citados en chat).

## [0.4.0] - 2026-11-29
### Added
- Evaluación externa Out-of-Distribution (`scripts/eval_meddocan_ood.py`) sobre 15 casos clínicos reales en español (`bigbio/meddocan`, BSC/SciELO) trazada en MLflow.
- Evaluación end-to-end del Agente Longitudinal ReAct (`scripts/eval_longitudinal_agent.py`) sobre historial de 2 años (63 estudios) trazada en MLflow: **5/5 escenarios OK** (`S1..S5`, activación *on-demand* de Skill `ficha-preconsulta`, `.ics` y guardrail adversarial).
- Mapa navegable del proyecto en PDF (`docs/Mapa_Proyecto_CliniTrace.pdf`) con links locales y a GitHub.

### Changed
- Prompt `CONSULTA_MEDICA` (`extract_v3`): ahora extrae también laboratorios explícitos embebidos en prosa médica con `source_quote` literal; en MEDDOCAN OOD (n=15) elevó los analitos extraídos de `68` a `88` (+29.4%) y redujo las alucinaciones numéricas de `7.35%` (5 en baseline) a `0.0%` mediante 2 autocorrecciones del loop verificador.
- Resiliencia en `clinical_agent.py`: uso de `invoke_with_retry` (`tenacity`) para absorber picos `503 UNAVAILABLE` también en consultas longitudinales y Streamlit.

## [0.3.0] - 2026-11-28
### Added
- Evaluación final congelada sobre `test` (40 docs) trazada en MLflow comparando Baseline Gemini (`85.0%`), Agente Gemini (`95.0%`), Agente+HITL Gemini (`95.0%`, `100%` metadata) y Agente Ollama local `qwen2.5:7b` en Radeon RX 580 (`94.9%` sobre válidos, `0.9570` score, `\$0.00`).
- Reporte experimental consolidado (`docs/resultados_experimentos.md`) y guion de presentación oral (`docs/presentacion_iaa_clinitrace.md`).
- Reintentos exponenciales `tenacity` para errores `503/504/429`, modo `json_object` nativo para Ollama, coerción defensiva de `null` en contratos Pydantic, barra de progreso Rich y carga PDF página por página (`load_raw_document_pages`).

## [0.2.0-alpha] - 2026-11-28
### Added
- Generador sintético de documentos clínicos argentinos (`dev=30`, `test=40`, auditoría de balance y cero solapamiento).
- Normalizador canónico de analitos/unidades y sensor determinista de grounding + guardrail de seguridad clínica.
- Baseline zero-shot y Grafo Agéntico en LangGraph (`route -> extract -> verify loop -> HITL interrupt -> SQLite idempotente`).
- Scoring function field-wise ponderada y runner de benchmark con MLflow Tracing (`tokens_per_resolved_doc` y `cost_per_resolved_doc_usd`).
- Agente Longitudinal ReAct con 5 tools (incluyendo exportación `.ics` y activación on-demand de la Skill `ficha-preconsulta`).
- Interfaz liviana en Streamlit con 4 pestañas y revisión de antecedentes (`docs/antecedentes.md`).
- Configuración dual verificada: Google Gemini API (`gemini-3.1-flash-lite`) + Ollama local (`qwen2.5:7b`).

## [0.1.0-alpha] - 2026-11-28
### Added
- Especificación inicial del proyecto (`SPEC.md`), reglas de agentic coding (`AGENTS.md`) y arquitectura documentada en ADRs (`docs/adr/0001` a `0003`).
- Skill curada `ficha-preconsulta` (`.agents/skills/ficha-preconsulta/SKILL.md`).
- Contratos de datos tipados con Pydantic v2 en `src/clinitrace/schemas.py`.
- Protección estricta de privacidad en `.gitignore` para separar datos sintéticos de eventuales pruebas con datos reales locales.
