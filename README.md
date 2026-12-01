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

# 4. Correr tests, linter y verificación reproducible
pytest -q
ruff check src tests scripts
bash scripts/run_checks.sh   # Linux/macOS

# 5. Evaluar Baseline vs Agente (con MLflow Tracing)
python -m clinitrace eval --split dev --mode baseline --provider google_genai
python -m clinitrace eval --split test --mode agent --provider google_genai --hitl simulated
python -m clinitrace eval --split test --mode agent --provider ollama --hitl off

# 6. Ingestar un estudio o consultar el Agente Longitudinal por CLI
python -m clinitrace ingest ruta/al/estudio.pdf --provider ollama
python -m clinitrace ask "Preparame una ficha pre-consulta para Endocrinología"

# 7. Levantar la interfaz liviana Streamlit (multi-paciente, calendario y carpeta) y MLflow UI
streamlit run src/clinitrace/ui/app.py
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

## Resumen de Resultados Experimentales (MLflow Tracing)

### Split Congelado `test` (40 docs sintéticos v2 · 0% alucinación numérica)

| Configuración / Motor | Resueltos | Weighted Score | Fechas | Metadata | Latencia p50 | Costo / resuelto | Privacidad |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline zero-shot** (`gemini-3.1-flash-lite`) | `85.0%` (34/40) | `0.9437` | `77.5%` | `0.9500` | `3.54 s` | `\$0.000222` | API externa |
| **Agente LangGraph** (`gemini-3.1-flash-lite`) | **`95.0%`** (38/40) | **`0.9845`** | **`100.0%`** | `0.9667` | `6.75 s` | `\$0.000286` | API externa |
| **Agente + HITL** (`gemini-3.1-flash-lite`) | **`95.0%`** (38/40) | **`0.9895`** | **`100.0%`** | **`100.0%`** | `0.02 s*` | `\$0.000360` | API externa |
| **Agente Local** (`ollama / qwen2.5:7b` RX 580) | **`94.9%`** (37/39) | **`0.9570`** | **`100.0%`** | `0.8376` | `18.96 s` | **`\$0.000000`** | **100% local** |

- **Validación Externa Out-of-Distribution (`bigbio/meddocan`, `n=30` casos clínicos reales · Local vs API):** Agente Gemini extrajo **`202` analitos reales (+39,3% vs `145` baseline)**, acertó **`100%` hospital/médico** y **redujo alucinaciones en un 92,8% (`6.90% → 0.50%`)**. Además, el **Agente Local GPU (`Ollama qwen2.5:7b` RX 580, `\$0.00`)** logró `30/30`, **`154` analitos**, `97.28%` grounding y **`4.55%` alucinación**, superando al Baseline cloud también en OOD real.
- **Validación Externa Longitudinal 10 Años (`MITRE Synthea`, 18 encuentros, 144 mediciones LOINC):** tras ampliar `normalization.py` con alias bilingües LOINC/UCUM y corregir Unicode micro (`µ → μ`), **Lab F1 subió de `0.677/0.823` a `1.000`** (`144/144` analitos unificados, `100%` unidades UCUM, `0.0%` alucinaciones). Cargado como 2do perfil multi-paciente (`José Luis Barreto`) en Streamlit.
- **LLM-as-a-Judge Binario (`judge.py` · MLflow):** sobre textos narrativos (`CONSULTA_MEDICA` e `IMAGEN_O_ESTUDIO`), confirmó `100%` fidelidad y seguridad clínica, elevando resolución del Agente a **`100.0%`** en Synthea (`0.9583`) y `test` (`0.9838`), con `cohen_kappa()` integrado.
- **Agente Longitudinal ReAct (Flujo 2 · Doble Validación):** **`5/5` escenarios OK** sobre el historial sintético de 2 años (`63` estudios) **y `5/5` escenarios OK** sobre el paciente externo **MITRE Synthea de 10 años (`synthea_barreto`)** orquestando las **6 tools completas** (incluyendo Skill `ficha-preconsulta` + `obtener_documento_original`, `.ics` y guardrail con `0` violaciones).

## Artefactos de Ingeniería Agéntica y Documentación

- **Guía Ejecutiva del Estado Actual (punto de entrada recomendado):** [docs/GUIA_ESTADO_ACTUAL_CLINITRACE.md](docs/GUIA_ESTADO_ACTUAL_CLINITRACE.md)
- **Informe Técnico Integral (lectura completa del proyecto, agente y benchmarks):** [docs/INFORME_TECNICO_CLINITRACE.md](docs/INFORME_TECNICO_CLINITRACE.md)
- **Mapa navegable en PDF (links locales y GitHub):** [docs/Mapa_Proyecto_CliniTrace.pdf](docs/Mapa_Proyecto_CliniTrace.pdf)
- Especificación del sistema e hipótesis: [SPEC.md](SPEC.md)
- Reporte experimental (`test` congelado · Local vs API · OOD · Juez): [docs/resultados_experimentos.md](docs/resultados_experimentos.md)
- Presentación PowerPoint final (12 slides + gráficos): [docs/Presentacion_TP_IAA_CliniTrace.pptx](docs/Presentacion_TP_IAA_CliniTrace.pptx)
- Guion de presentación oral (15 min) y guía de defensa (12 Q&A): [docs/presentacion_iaa_clinitrace.md](docs/presentacion_iaa_clinitrace.md) · [docs/guia_defensa_oral.md](docs/guia_defensa_oral.md)
- Revisión de mercado y literatura científica: [docs/antecedentes.md](docs/antecedentes.md)
- Reglas para agentes de código: [AGENTS.md](AGENTS.md)
- Decisiones de arquitectura (ADRs): [docs/adr/](docs/adr/)
- Skill curada de ficha pre-consulta: [.agents/skills/ficha-preconsulta/SKILL.md](.agents/skills/ficha-preconsulta/SKILL.md)
- Historial de cambios: [CHANGELOG.md](CHANGELOG.md)
