# CliniTrace — Sistema Agéntico de Historia Clínica Longitudinal

Trabajo Práctico Integrador — **Inteligencia Artificial Agéntica (UBA, 2026)**.

Sistema Software 3.0 basado en **LangGraph**, **verificación determinista de grounding**, **Human-in-the-Loop (`interrupt`)**, **MLflow Tracing** e **inferencia dual (Gemini API + Ollama local)** para transformar estudios médicos heterogéneos (PDFs, informes narrativos, turnos y correos) en una historia clínica estructurada, trazable y consultable.

> **Aviso de seguridad clínica:** CliniTrace es una herramienta de organización, extracción trazable y preparación de consultas. **No realiza diagnósticos médicos ni prescribe tratamientos.**

## Inicio Rápido

```bash
# 1. Crear entorno virtual e instalar dependencias
python -m venv .venv
.venv\Scripts\activate   # En Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

# 2. Configurar variables de entorno
copy .env.example .env   # Agregar GOOGLE_API_KEY o configurar Ollama local

# 3. Generar dataset sintético reproducible (dev / test)
python -m clinitrace generate-dataset --seed 42

# 4. Correr tests y linter
pytest -q
ruff check src tests

# 5. Evaluar Baseline vs Agente (con MLflow Tracing)
python -m clinitrace eval --split dev --mode baseline --provider google_genai
python -m clinitrace eval --split dev --mode agent --provider google_genai
python -m clinitrace eval --split dev --mode agent --provider ollama

# 6. Ingestar un estudio o consultar el Agente Longitudinal por CLI
python -m clinitrace ingest ruta/al/estudio.pdf --provider ollama
python -m clinitrace ask "Preparame una ficha pre-consulta para Endocrinología"

# 7. Levantar la interfaz liviana Streamlit y/o MLflow UI
streamlit run src/clinitrace/ui/app.py
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

## Artefactos de Ingeniería Agéntica y Documentación

- **Informe Técnico Integral (lectura completa del proyecto, agente y benchmarks):** [docs/INFORME_TECNICO_CLINITRACE.md](docs/INFORME_TECNICO_CLINITRACE.md)
- **Mapa navegable en PDF (links locales y GitHub):** [docs/Mapa_Proyecto_CliniTrace.pdf](docs/Mapa_Proyecto_CliniTrace.pdf)
- Especificación del sistema e hipótesis: [SPEC.md](SPEC.md)
- Reporte experimental (`test` congelado · Local vs API): [docs/resultados_experimentos.md](docs/resultados_experimentos.md)
- Presentación PowerPoint final (10 slides + gráficos): [docs/Presentacion_TP_IAA_CliniTrace.pptx](docs/Presentacion_TP_IAA_CliniTrace.pptx)
- Guion de presentación oral (15 min) y guía de defensa (12 Q&A): [docs/presentacion_iaa_clinitrace.md](docs/presentacion_iaa_clinitrace.md) · [docs/guia_defensa_oral.md](docs/guia_defensa_oral.md)
- Revisión de mercado y literatura científica: [docs/antecedentes.md](docs/antecedentes.md)
- Reglas para agentes de código: [AGENTS.md](AGENTS.md)
- Decisiones de arquitectura (ADRs): [docs/adr/](docs/adr/)
- Skill curada de ficha pre-consulta: [.agents/skills/ficha-preconsulta/SKILL.md](.agents/skills/ficha-preconsulta/SKILL.md)
- Historial de cambios: [CHANGELOG.md](CHANGELOG.md)
