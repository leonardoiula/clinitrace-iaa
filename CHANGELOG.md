# Changelog

Todos los cambios relevantes del proyecto se registran aquí.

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
