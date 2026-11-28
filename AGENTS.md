# AGENTS.md — Reglas de Desarrollo para Agentes de Código

## Principios del Repositorio
1. **Privacidad primero:** Nunca commitear, loguear en texto público ni enviar a tests datos médicos reales (PHI/PII). Todo dato real vive en `data/private/` (gitignored). El benchmark público usa exclusivamente datos sintéticos reproducibles con semilla fija.
2. **Seguridad clínica:** El sistema **nunca diagnostica ni prescribe**. Cualquier cambio en prompts o guardrails debe preservar esta restricción y pasar los tests de guardrails.
3. **Software 3.0 disciplinado:** Ningún cambio en prompts o arquitectura se considera "mejora" sin medirlo en `dev` contra el baseline y registrar la traza en MLflow. El split `test` permanece congelado hasta la evaluación final.
4. **Cuidar Prefix Caching:** Mantener estables los system prompts y el catálogo de tools durante una ejecución de grafo; no mutar definiciones de tools dinámicamente entre pasos.

## Comandos Clave
- Instalar en modo editable: `pip install -e ".[dev]"`
- Tests unitarios y de contrato: `pytest -q`
- Linter: `ruff check src tests`
- Generar dataset sintético (`dev`/`test`): `python -m clinitrace generate-dataset --seed 42`

## Convenciones de Ingeniería
- Python 3.12+, tipado estricto con Pydantic v2 para todos los contratos entre nodos y tools.
- Escrituras en SQLite siempre **idempotentes** (deduplicación por `document_hash` / `event_id`).
- Todo loop en LangGraph debe tener un tope explícito (`MAX_RETRIES`, `MAX_STEPS`).
- Toda decisión de arquitectura relevante se documenta como un ADR inmutable en `docs/adr/` y los cambios visibles se registran en `CHANGELOG.md`.
