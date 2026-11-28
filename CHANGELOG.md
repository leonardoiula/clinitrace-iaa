# Changelog

Todos los cambios relevantes del proyecto se registran aquí.

## [0.1.0-alpha] - 2026-11-28
### Added
- Especificación inicial del proyecto (`SPEC.md`), reglas de agentic coding (`AGENTS.md`) y arquitectura documentada en ADRs (`docs/adr/0001` a `0003`).
- Skill curada `ficha-preconsulta` (`.agents/skills/ficha-preconsulta/SKILL.md`).
- Contratos de datos tipados con Pydantic v2 en `src/clinitrace/schemas.py`.
- Protección estricta de privacidad en `.gitignore` para separar datos sintéticos de eventuales pruebas con datos reales locales.
