# PROGRESS.md — Estado de Sesión (CliniTrace · TP IAA 2026)

**Última actualización:** 2026-11-30 (`v0.5.2`)  
**Repositorio GitHub (privado):** `https://github.com/leonardoiula/clinitrace-iaa` (`main`)

---

## 1. Estado Actual (Completado y Verificado)

- [x] **Artefactos de Agentic Coding:** `SPEC.md`, `AGENTS.md`, `CHANGELOG.md`, 3 ADRs (`docs/adr/0001..0003`), Skill curada (`.agents/skills/ficha-preconsulta/SKILL.md`), `Dockerfile`, `docker-compose.yml`, `Makefile`.
- [x] **Generador Sintético v2 (`seed=42`):** 70 docs (`dev=30`, `test=40`, `0` solapamiento), 162 analitos (37% alterados), 9 plantillas (incluye tablas *Actual vs Anterior*, paneles multipágina y facturas médicas trampa).
- [x] **Core Agéntico (`LangGraph`):**
  - Flujo 1: `parse_and_route → extract_structured → verify_and_normalize (loop MAX_RETRIES=2) → human_review (interrupt + checkpointer) → persist_record (SQLite idempotente + .ics)`.
  - Flujo 2: Agente Longitudinal ReAct con **6 tools patient-scoped**, activación *on-demand* de `SKILL.md` y guardrail clínico (cero diagnóstico/prescripción).
- [x] **Inferencia Dual & Fiabilidad:** `gemini-3.1-flash-lite` (Free Tier + `tenacity` backoff) y `Ollama qwen2.5:7b` local en Radeon RX 580 8 GB Vulkan (`response_format=json_object`, coerción defensiva de `null` y escala `0..100`).
- [x] **Evaluación Congelada en `test` (40 docs · MLflow Tracing):**
  - Baseline Gemini: `85.0%` resueltos (`0.9437`), fechas `77.5%`, `\$0.000222/doc`.
  - Agente Gemini: `95.0%` resueltos (`0.9845`), fechas `100.0%`, `\$0.000286/doc`.
  - Agente + HITL Gemini: `95.0%` resueltos (`0.9895`), metadata `100.0%`, pendientes HITL `0.0%`, `\$0.000360/doc`.
  - Agente Local Ollama (`qwen2.5:7b` RX 580): `94.9%` resueltos sobre válidos (`0.9570`), `0.0%` alucinación, `\$0.00`, 100% privado (supera al Baseline cloud).
- [x] **Validación Externa OOD (`bigbio/meddocan`, `n=30` casos clínicos reales · Local GPU vs API · MLflow):** Agente Gemini (`30/30`, `202` analitos +39.3%, `0.50%` alucinación = -92.8% vs Baseline `6.90%`) y **Agente Local GPU (`Ollama qwen2.5:7b` RX 580, `timeout=180s`, `\$0.00`)** (`30/30`, `154` analitos, `97.28%` grounding, `4.55%` alucinación, superando al Baseline cloud también en OOD real).
- [x] **Validación Externa Longitudinal 10 Años (`MITRE Synthea`, 18 encuentros, 144 labs LOINC · MLflow):** upgrade bilingüe LOINC/UCUM + fix Unicode micro (`µ → μ`) llevó **Lab F1 de `0.677/0.823` a `1.000`**, **Canon Match `100%` (`144/144`)**, **Unit Match `100%`**, `0.0%` alucinaciones. Perfil `José Luis Barreto` cargado en `data/runtime/clinitrace.db`.
- [x] **LLM-as-a-Judge Binario (`judge.py`, `eval_narrative_judge.py` · MLflow):** rúbrica binaria ciega + `cohen_kappa()` sobre textos narrativos confirmó `100%` fidelidad y seguridad clínica (`Synthea: 77.8% -> 100.0%`, `test: 92.5% -> 100.0%`).
- [x] **Validación Longitudinal End-to-End (Flujo 2 · Doble Validación · MLflow):** **5/5 escenarios OK** sobre historial sintético de 2 años (`63` estudios) **y 5/5 escenarios OK** sobre paciente externo **MITRE Synthea de 10 años (`synthea_barreto`)** orquestando las **6 tools completas** (Skill `ficha-preconsulta` + `obtener_documento_original`, `.ics` y guardrail con `0` violaciones).
- [x] **Validación Real Local (Gmail → `data/private/`, gitignored):** `estudio_patologia.pdf` (3 págs) procesado 100% offline con Ollama (`grounding=100%`, HITL disparado correctamente).
- [x] **UX Frontline (`v0.5.0`–`v0.5.1`):** soporte multi-paciente (`patient_id`), vault de originales + visor lado a lado, **calendario mensual visual** en Agenda y **carga por carpeta local** con inventario de archivos no procesables (`.zip`, `.dcm`).
- [x] **Entregables de Defensa:** `docs/GUIA_ESTADO_ACTUAL_CLINITRACE.md`, `docs/INFORME_TECNICO_CLINITRACE.md`, `docs/Presentacion_TP_IAA_CliniTrace.pptx` (11 slides + 2 gráficos), `docs/Mapa_Proyecto_CliniTrace.pdf`, `docs/resultados_experimentos.md`, `docs/antecedentes.md`, `docs/presentacion_iaa_clinitrace.md` y `docs/guia_defensa_oral.md` (12 Q&A).
- [x] **Calidad de Código:** **`41/41` tests `pytest` en verde**, `ruff check src tests scripts` limpio, **0 archivos privados** en Git.

---

## 2. Cómo Retomar Mañana (Comandos Rápidos)

```powershell
cd "d:\Documentos\Estudio\Maestria\maestria\IAA\tp_2\clinitrace"

# 1. Validar entorno y tests
.venv\Scripts\pytest.exe -q

# 2. (Opcional) Levantar inferencia local Ollama en tu Radeon RX 580
C:\Users\leona\AppData\Local\Programs\Ollama\ollama.exe serve

# 3. Levantar MLflow UI (http://127.0.0.1:5000)
.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000

# 4. Levantar interfaz Streamlit (http://127.0.0.1:8501)
.venv\Scripts\python.exe -m streamlit run src/clinitrace/ui/app.py --server.address 127.0.0.1 --server.port 8501
```

---

## 3. Pendientes Opcionales para Mañana (Pulido Pre-Entrega Jueves)

1. Recorrer la demo en vivo en Streamlit (`localhost:8501`) y verificar tiempos de la demo (< 3 min).
2. Revisar visualmente las 10 slides de `docs/Presentacion_TP_IAA_CliniTrace.pptx` en PowerPoint y ajustar cualquier texto/diseño a gusto.
3. Probar la ingesta página por página (`load_raw_document_pages`) sobre `data/private/estudio_centralab.pdf` en local con Ollama.
4. Ensayar oralmente los 15 minutos con `docs/guia_defensa_oral.md`.
5. Antes de entregar el jueves: pasar el repo de GitHub a **público** o agregar a los docentes como colaboradores.
