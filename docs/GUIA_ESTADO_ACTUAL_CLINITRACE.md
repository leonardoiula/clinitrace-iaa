# CliniTrace — Guía Completa del Estado Actual (`v0.5.2`)

**Autor:** Leonardo Iula  
**Materia:** Inteligencia Artificial Agéntica (Maestría en Explotación de Datos y Descubrimiento del Conocimiento — UBA, 2026)  
**Repositorio GitHub:** `https://github.com/leonardoiula/clinitrace-iaa` (`main`)  
**Fecha de corte:** 30 de noviembre de 2026  
**Estado de calidad:** `41/41` tests `pytest` en verde · `ruff check` limpio · **0 archivos privados en Git**

---

## 1. ¿Qué es CliniTrace y qué problema resuelve?

**CliniTrace** es un sistema **Software 3.0** que transforma estudios médicos desordenados (PDFs de laboratorios, informes de imágenes, notas de consulta externa, correos con turnos y carpetas descargadas) en una **historia clínica longitudinal estructurada, multi-paciente, verificable y 100% trazable al documento original**.

- **Usuario objetivo:** pacientes con seguimiento médico complejo (múltiples especialistas) y sus acompañantes; secundariamente el médico en consulta, que recibe una **Ficha Pre-Consulta** lista con evolución de biomarcadores y acceso al texto médico original.
- **Límite estricto de seguridad clínica:** CliniTrace **nunca diagnostica enfermedades ni prescribe o ajusta dosis de medicamentos**. Ese límite se verifica por código tanto en la ingesta como en el chat longitudinal.
- **Privacidad PHI (*Local-First*):** soporta inferencia dual (**Gemini API Free Tier** para benchmarks públicos/sintéticos y **Ollama local `qwen2.5:7b` en Radeon RX 580** para documentos médicos reales 100% offline). Todo dato real vive en `data/private/` (ignorado por Git).

---

## 2. Cómo funciona por dentro (Arquitectura de 2 Flujos)

```mermaid
flowchart LR
    A["PDF / Texto / Carpeta local"] --> B["parse_and_route<br/>(Clasifica y filtra ruido)"]
    B --> C["extract_structured<br/>(Pydantic v2 + prompt por categoría)"]
    C --> D["verify_and_normalize<br/>(LOINC/UCUM + grounding literal + guardrail)"]
    D -->|"Fallo grounding (<=2 reintentos)"| C
    D -->|"Metadata faltante o cruce de paciente"| E["human_review<br/>(LangGraph interrupt HITL)"]
    D -->|"Verificado OK"| F["persist_record<br/>(SQLite multi-paciente + Vault original)"]
    E --> F
    F --> G["Agente Longitudinal ReAct<br/>(6 Tools + Skill ficha-preconsulta)"]
```

### Flujo 1 — Pipeline de Ingesta Agéntica (`src/clinitrace/pipeline/ingestion_graph.py`)
1. **Ruteo y filtro de ruido (`parse_and_route`):** clasifica el documento (`LABORATORIO`, `IMAGEN_O_ESTUDIO`, `CONSULTA_MEDICA`, `TURNO_O_ADMINISTRATIVO`, `NO_CLINICO`), descartando facturas, promos y mails administrativos.
2. **Extracción estructurada (`extract_structured`):** usa contratos **Pydantic v2** (`ClinicalDocumentRecord`, `LabResultItem`) y prompts especializados (`extract_v3`) que exigen una cita literal (`source_quote`) por cada valor numérico, incluso cuando los análisis están embebidos en prosa médica.
3. **Verificación determinista (`verify_and_normalize`):**
   - Normaliza sinónimos locales y estándares internacionales **LOINC/UCUM** (`src/clinitrace/normalization.py`: `Tirotrofina -> TSH`, `Glomerular filtration rate -> eGFR`, `Urea nitrogen -> Urea`, `10*3/uL -> x10^3/uL`, `µ -> u`).
   - Recalcula determinísticamente `flag` (`ALTO`, `BAJO`, `NORMAL`) a partir de `(value, ref_min, ref_max)`.
   - Comprueba **grounding literal** en el texto fuente (`src/clinitrace/verifier.py`). Si detecta una alucinación numérica, devuelve el error al LLM y reintenta (hasta `MAX_RETRIES=2`).
4. **Human-in-the-Loop real (`human_review`):** pausa el grafo con `interrupt()` de LangGraph si falta metadata crítica (fecha, médico, especialidad), si baja la confianza, o si el nombre del paciente en el documento no coincide con el perfil activo.
5. **Persistencia trazable (`persist_record`):** guarda en SQLite (`data/runtime/clinitrace.db`) con aislamiento estricto por `patient_id`, idempotencia por hash `sha256`, y copia el archivo original en `data/runtime/vault/<patient_id>/`.

### Flujo 2 — Agente Longitudinal ReAct (`src/clinitrace/agent/clinical_agent.py`)
Opera exclusivamente sobre los datos del `patient_id` activo usando **6 tools con contratos Pydantic**:
1. `buscar_estudios` (filtra por categoría, especialidad, fechas o texto)
2. `evolucion_biomarcador` (serie temporal unificada por sinónimos AR + LOINC)
3. `listar_fuera_de_rango` (valores alterados con trazabilidad `doc_id`)
4. `gestionar_turnos` (listar, agendar idempotentemente y exportar `.ics`)
5. `obtener_documento_original` (evoca el texto médico original íntegro y la ruta del archivo fuente)
6. `leer_skill_ficha_preconsulta` (carga *on-demand* `.agents/skills/ficha-preconsulta/SKILL.md` de 6 secciones)

---

## 3. Qué tiene hoy la Interfaz Web (`src/clinitrace/ui/app.py`)

La app Streamlit cuenta con **selector multi-paciente** en la barra lateral y **2 perfiles precargados** listos para demo:
- **Paciente Demo (Valeria Mendoza):** 63 estudios sintéticos argentinos (2025–2026), 12 puntos de TSH, 60 alertas y 10 turnos.
- **José Luis Barreto (MITRE Synthea):** 18 encuentros reales multi-año (2017–2026), 10 biomarcadores LOINC (`eGFR`, `Creatinina`, `Glucemia`, `Urea`, electrolitos), 37 alertas y 2 turnos.

Sus **4 pestañas** cubren todo el ciclo de uso:
1. **Ingesta de Estudios:** carga individual (PDF/TXT/texto pegado) o **ingesta por carpeta local** (`folder_scanner.py`) que procesa estudios soportados y **lista en un inventario separado los archivos que el modelo no procesa** (`.zip`, `.dcm`, `.jpg`) con opción de registrarlos como referencia en la historia clínica. Incluye resolución interactiva de pausas `interrupt()` HITL.
2. **Historia Clínica Longitudinal:** tabla interactiva con **analitos/hallazgos vinculados**; al hacer clic en cualquier fila se abre el **Visor Lado a Lado** (datos estructurados + texto médico original íntegro + botón de descarga del archivo fuente) y gráficos dinámicos de evolución de biomarcadores.
3. **Agenda de Turnos:** **Calendario Mensual visual** con badges de estado por color (`pendiente`, `realizado`, `cancelado`), formulario para agendar turnos nuevos y descarga de calendario estándar `.ics`.
4. **Asistente Longitudinal y Ficha Pre-Consulta:** selectores dinámicos de **Especialidad** y **Biomarcador** poblados desde la base del paciente activo, chat ReAct con guardrail clínico y panel desplegable de **documentos originales citados** por el agente.

---

## 4. Resumen Completo de Benchmarks y Mejoras (MLflow Tracing)

Todos los experimentos están registrados en `sqlite:///mlflow.db` (experimento `clinitrace-iaa`):

| # | Benchmark | Dataset / Alcance | Resultado Principal | Mejora o Hallazgo Clave |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Split `test` congelado** (Local vs API) | 40 docs sintéticos v2 (`0` overlap con `dev`) | **Agente Gemini:** `95.0%` resueltos (`0.9845`), fechas `100%` (vs Baseline `85.0%`, `0.9437`). **Agente + HITL:** `0.9895`, metadata `100%`, pendientes `0%`. **Ollama local `qwen2.5:7b` (RX 580):** `94.9%` (`0.9570`), **`\$0.00`**, 100% privado. | **H1, H2 y H3 validadas:** el agente sobre un modelo local de 7B **supera al Baseline cloud de Gemini** con `0.0%` alucinación numérica. |
| **2** | **OOD Español Real (`bigbio/meddocan`)** | **30 casos clínicos reales** BSC/SciELO (Local vs API) | **Agente Gemini:** `30/30`, `100%` hosp/méd, **`202` analitos (+39.3% vs `145` baseline)**, **`1` alucinación (`0.50%` vs `6.90%`)**. **Agente Local GPU (`qwen2.5:7b`):** `30/30`, **`154` analitos**, `97.28%` grounding, **`4.55%` alucinación** (`\$0.00`). | **Error Analysis `v2 → v3` + fix `timeout=180s`:** incluso en prosa real OOD, el **Agente local 7B supera al Baseline cloud** (`4.55%` vs `6.90%` alucinación; `154` vs `145` analitos). |
| **3** | **OOD 10 años LOINC (`MITRE Synthea`)** | 18 encuentros (2017–2026), 144 mediciones LOINC | Tras upgrade bilingüe (`v0 → v1`): **Lab F1 `0.677/0.823 → 1.000`**, **Canon Match `100%` (`144/144`)**, **Unit Match `100%`**, `0.0%` alucinaciones. | **Error Analysis `v0 → v1`:** se sumaron alias LOINC/UCUM y se corrigió un bug Unicode real en el signo micro (`µ → μ` tras NFKD). |
| **4** | **LLM-as-a-Judge Binario** (`judge.py`) | 19 docs narrativos (Synthea + `test`) | Synthea Agente: **`77.8% → 100.0%`** (`0.9583`); `test` Agente: **`92.5% → 100.0%`** (`0.9838`, corrigiendo `test_cons_028/031`), **`100%` fidelidad/seguridad**. | Confirmó que los falsos negativos narrativos eran sesgo léxico frente a paráfrasis y traducciones EN→ES; incluye `cohen_kappa()` para calibración humana. |
| **5** | **Agente Longitudinal ReAct** (Flujo 2) | 63 estudios sintéticos (2 años) + **18 estudios Synthea (10 años)** | **`5/5` OK en Valeria Mendoza** y **`5/5` OK en José Luis Barreto (Synthea externo)**, `0` violaciones clínicas. | En Synthea externo (`S3`), orquestó **las 6 tools completas** (Skill `ficha-preconsulta` + `obtener_documento_original`), resolvió `eGFR`, exportó `.ics` y rechazó diagnóstico/diálisis. |
| **6** | **Validación Real Gmail** (100% local) | `data/private/` (gitignored), Ollama `qwen2.5:7b` | `8/10` mails médicos resultaron ruido; informe de patología (3 págs) logró **`grounding = 100%`** y disparó HITL correctamente. | Protocolo de 6 págs motivó `load_raw_document_pages()` para extracción página por página en modelos 7B. |

### Conclusiones Principales y Espacios Reales de Mejora
- **Tesis Software 3.0 validada por partida doble:** tanto en `test` sintético (`0.9570` vs `0.9437`) como en **MEDDOCAN OOD real (`n=30`)** (`4.55%` vs `6.90%` alucinación; `154` vs `145` analitos; `30/30` vs `29/30`), **un modelo abierto local de 7B dentro del grafo verificado supera al Baseline zero-shot de Gemini en la nube**.
- **Sensores deterministas a costo `\$0.00`:** el verificador redujo alucinaciones en un **92.8%** en Gemini (`6.90% → 0.50%`) y **34%** en Ollama, y el normalizador LOINC/UCUM elevó Lab F1 a **`1.000`** sin tokens extra.
- **Generalización del Flujo 2 (Agente Longitudinal):** **`5/5` (`100%`)** tanto en el historial sintético de 2 años como en el paciente externo **MITRE Synthea de 10 años**, con **`0` violaciones clínicas**.
- **Espacios de mejora identificados:** (1) afinar `ROUTER_SYSTEM_PROMPT` para que 7B local no clasifique historias clínicas con labs embebidos como `LABORATORIO` (`hospital_acc = 72.2%`); (2) descarte duro en producción de cualquier analito con `val_ok=False` sin aprobación HITL; (3) **Map-Reduce con `Send()`** en LangGraph para bajar la latencia p50 local (`88.94 s` en textos de ~3.100 tokens); (4) anotación humana (~20 notas) para calibrar `cohen_kappa()` con un juez *cross-family*.

---

## 5. Mapa Rápido de Archivos para Leer y Entregar

- **Esta guía ejecutiva:** `docs/GUIA_ESTADO_ACTUAL_CLINITRACE.md`
- **Informe Técnico Detallado:** `docs/INFORME_TECNICO_CLINITRACE.md`
- **Reporte Experimental completo:** `docs/resultados_experimentos.md`
- **Presentación final (12 slides + gráficos):** `docs/Presentacion_TP_IAA_CliniTrace.pptx`
- **Guion oral (15 min) y Defensa (12 Q&A):** `docs/presentacion_iaa_clinitrace.md` · `docs/guia_defensa_oral.md`
- **Mapa visual navegable en PDF:** `docs/Mapa_Proyecto_CliniTrace.pdf`
- **Artefactos de Agentic Coding:** `SPEC.md`, `AGENTS.md`, `CHANGELOG.md`, `docs/adr/0001..0003`, `.agents/skills/ficha-preconsulta/SKILL.md`

---

## 6. Checklist Rápido para la Demo y Entrega (Jueves 2026-12-03)

### Levantar el entorno para la demo en vivo (3 comandos)
```powershell
cd "d:\Documentos\Estudio\Maestria\maestria\IAA\tp_2\clinitrace"

# 1. (Opcional) Validar que todo pasa en verde (41 tests)
.venv\Scripts\pytest.exe -q

# 2. Terminal 1 — MLflow UI (http://127.0.0.1:5000)
.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000

# 3. Terminal 2 — Streamlit UI (http://127.0.0.1:8501)
.venv\Scripts\python.exe -m streamlit run src/clinitrace/ui/app.py --server.address 127.0.0.1 --server.port 8501
```
*(Si además querés demostrar inferencia 100% local con GPU RX 580, levantá en otra terminal `C:\Users\leona\AppData\Local\Programs\Ollama\ollama.exe serve`.)*

### Pendientes administrativos antes del jueves
1. **GitHub:** pasar `leonardoiula/clinitrace-iaa` a **público** o invitar como colaboradores a los 3 docentes (Edgar Altszyler, Matías Grinberg, Francis Felici).
2. **Discord de la materia:** avisar a los docentes que realizaste el TP en modalidad individual con proyecto nuevo (**CliniTrace**).
3. **Ensayo oral:** repasar las 11 slides de `docs/Presentacion_TP_IAA_CliniTrace.pptx` y las 12 preguntas de `docs/guia_defensa_oral.md`.
