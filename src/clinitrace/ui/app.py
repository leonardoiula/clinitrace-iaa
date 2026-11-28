"""Frontend liviano en Streamlit para demostrar CliniTrace de punta a punta.

Tabs:
1. Ingesta & HITL Conversacional (LangGraph interrupt + resume)
2. Historia Clínica & Evolución de Biomarcadores
3. Agenda de Turnos & Exportar .ics
4. Asistente Longitudinal & Ficha Pre-Consulta (Agente ReAct + Skill + Guardrails)
"""

from __future__ import annotations

import uuid

import pandas as pd
import streamlit as st
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from clinitrace.agent.clinical_agent import ask_clinical_agent
from clinitrace.config import PROJECT_ROOT, get_settings
from clinitrace.data.pdf_loader import extract_text_from_pdf
from clinitrace.data.synthetic import load_split
from clinitrace.pipeline.ingestion_graph import build_ingestion_graph
from clinitrace.schemas import AppointmentRecord, RawDocument
from clinitrace.storage import ClinicalStore

st.set_page_config(page_title="CliniTrace · Historia Clínica Agéntica", layout="wide")


def _get_store() -> ClinicalStore:
    settings = get_settings()
    db_path = settings.db_path
    if not db_path.is_absolute():
        db_path = PROJECT_ROOT / db_path
    return ClinicalStore(db_path)


if "checkpointer" not in st.session_state:
    st.session_state.checkpointer = InMemorySaver()
if "pending_hitl" not in st.session_state:
    st.session_state.pending_hitl = None
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []

settings = get_settings()
store = _get_store()

st.title("CliniTrace — Historia Clínica Longitudinal Agéntica")
st.caption(
    "TP Integrador IA Agéntica (UBA 2026) · LangGraph + Sensor Determinista + HITL + MLflow + Local/API. "
    "**Aviso:** No diagnostica ni prescribe tratamientos."
)

with st.sidebar:
    st.header("Configuración de Motor LLM")
    provider = st.selectbox(
        "Proveedor",
        options=["google_genai", "ollama", "mock"],
        index=["google_genai", "ollama", "mock"].index(settings.llm_provider),
        help="Usá 'ollama' para privacidad total en local con documentos reales.",
    )
    default_model = (
        settings.gemini_model
        if provider == "google_genai"
        else (settings.ollama_model if provider == "ollama" else "mock-agent")
    )
    model_name = st.text_input("Modelo", value=default_model)
    hitl_enabled = st.toggle("Activar Human-in-the-Loop (interrupt)", value=True)

    st.divider()
    st.subheader("Cargar demo sintética rápida")
    if st.button("Cargar 10 estudios sintéticos (dev)", use_container_width=True):
        ds_dir = PROJECT_ROOT / "data" / "synthetic"
        if (ds_dir / "dev.jsonl").exists():
            docs = load_split(ds_dir, "dev")[:10]
            loaded = 0
            for gt in docs:
                if gt.expected.is_relevant_clinical:
                    store.upsert_document(
                        gt.doc_id, gt.raw_document.filename, gt.raw_document.raw_text, gt.expected
                    )
                    loaded += 1
            st.success(f"Se cargaron {loaded} estudios sintéticos en la base local.")
        else:
            st.error("Primero corré `python -m clinitrace generate-dataset`.")

tab_ingest, tab_history, tab_calendar, tab_chat = st.tabs(
    [
        "1. Ingesta & HITL",
        "2. Historia Clínica & Tendencias",
        "3. Agenda de Turnos (.ics)",
        "4. Asistente & Ficha Pre-Consulta",
    ]
)

with tab_ingest:
    st.subheader("Ingestar estudio clínico (PDF o texto/mail)")
    uploaded = st.file_uploader("Subí un PDF o TXT", type=["pdf", "txt"])
    pasted_text = st.text_area("O pegá el texto de un estudio / correo médico", height=160)

    raw_text = ""
    filename = "documento_manual.txt"
    if uploaded is not None:
        filename = uploaded.name
        if uploaded.name.lower().endswith(".pdf"):
            tmp_pdf = PROJECT_ROOT / "data" / "runtime" / f"_tmp_{uploaded.name}"
            tmp_pdf.parent.mkdir(parents=True, exist_ok=True)
            tmp_pdf.write_bytes(uploaded.getvalue())
            raw_text = extract_text_from_pdf(tmp_pdf)
        else:
            raw_text = uploaded.getvalue().decode("utf-8", errors="replace")
    elif pasted_text.strip():
        raw_text = pasted_text.strip()

    if st.button("Procesar con Grafo Agéntico", type="primary", disabled=not raw_text):
        thread_id = f"ui_{uuid.uuid4().hex[:8]}"
        raw_doc = RawDocument(
            doc_id=f"doc_{uuid.uuid4().hex[:8]}",
            filename=filename,
            raw_text=raw_text,
            source_channel="pdf" if filename.lower().endswith(".pdf") else "email_text",
        )
        graph = build_ingestion_graph(
            settings=settings,
            provider=provider,
            model_name=model_name,
            store=store,
            checkpointer=st.session_state.checkpointer,
        )
        with st.spinner("Ejecutando ruteo, extracción y verificación de grounding..."):
            result = graph.invoke(
                {
                    "raw_doc": raw_doc,
                    "hitl_mode": "interactive" if hitl_enabled else "off",
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "trace_events": [],
                },
                config={"configurable": {"thread_id": thread_id}},
            )
        if "__interrupt__" in result:
            st.session_state.pending_hitl = {
                "thread_id": thread_id,
                "provider": provider,
                "model_name": model_name,
                "payload": result["__interrupt__"][0].value,
            }
            st.warning("El agente pausó para confirmación/contexto humano (`interrupt`).")
        else:
            st.session_state.pending_hitl = None
            st.success(
                f"Documento procesado y guardado ({result['record'].category.value}). "
                f"Grounding: {result['verification'].grounding_rate:.0%}"
            )
            st.json(result["record"].model_dump(mode="json"))

    if st.session_state.pending_hitl:
        pending = st.session_state.pending_hitl
        payload = pending["payload"]
        st.info("**Motivos de pausa HITL:** " + " | ".join(payload.get("reasons", [])))
        with st.expander("Ver borrador extraído antes de confirmar"):
            st.json(payload.get("current_record", {}))

        user_reply = st.text_input(
            "Completá en lenguaje natural (ej. 'Me lo pidió la Dra. Gómez de Endocrinología') o escribí 'OK':"
        )
        if st.button("Confirmar y guardar en Historia Clínica"):
            graph = build_ingestion_graph(
                settings=settings,
                provider=pending["provider"],
                model_name=pending["model_name"],
                store=store,
                checkpointer=st.session_state.checkpointer,
            )
            resumed = graph.invoke(
                Command(resume=user_reply or "OK"),
                config={"configurable": {"thread_id": pending["thread_id"]}},
            )
            st.session_state.pending_hitl = None
            st.success("Metadata incorporada y registro persistido en SQLite.")
            st.json(resumed["record"].model_dump(mode="json"))

with tab_history:
    st.subheader("Historia Clínica Longitudinal")
    docs = store.search_documents(limit=100)
    if not docs:
        st.info("Todavía no hay estudios cargados. Usá la pestaña 1 o el botón lateral de demo.")
    else:
        df_docs = pd.DataFrame(
            [
                {
                    "Fecha": d["study_date"],
                    "Categoría": d["category"],
                    "Título": d["study_title"] or d["filename"],
                    "Especialidad": d["specialty"] or "No informado",
                    "Médico": d["ordering_physician"] or "No informado",
                    "Institución": d["provider_name"] or "No informado",
                }
                for d in docs
            ]
        )
        st.dataframe(df_docs, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Evolución de Biomarcador")
            analyte_query = st.selectbox(
                "Biomarcador canónico",
                options=[
                    "TSH",
                    "T4 Libre",
                    "Ferritina",
                    "Hemoglobina",
                    "Vitamina D",
                    "Glucemia",
                    "HbA1c",
                    "Colesterol LDL",
                ],
            )
            series = store.get_biomarker_series(analyte_query)
            if series:
                df_s = pd.DataFrame(series)
                st.line_chart(df_s.set_index("study_date")["value"])
                st.dataframe(
                    df_s[["study_date", "value_text", "unit", "ref_text", "flag", "source_quote"]],
                    use_container_width=True,
                )
            else:
                st.caption(f"Sin mediciones registradas para {analyte_query}.")

        with col2:
            st.markdown("#### Valores Fuera de Rango (con cita fuente)")
            alerts = store.get_out_of_range()
            if alerts:
                st.dataframe(
                    pd.DataFrame(alerts)[
                        ["study_date", "analyte_canonical", "value_text", "unit", "flag", "ref_text"]
                    ],
                    use_container_width=True,
                )
            else:
                st.caption("Sin valores fuera de rango registrados.")

with tab_calendar:
    st.subheader("Agenda de Turnos Médicos")
    appts = store.list_appointments()
    if appts:
        st.dataframe(pd.DataFrame(appts), use_container_width=True)
        ics_path = store.export_appointments_ics(PROJECT_ROOT / "data" / "runtime" / "turnos.ics")
        st.download_button(
            "Descargar agenda (.ics para Google/Apple Calendar)",
            data=ics_path.read_bytes(),
            file_name="turnos_clinitrace.ics",
            mime="text/calendar",
        )
    else:
        st.info("No hay turnos agendados todavía.")

    with st.form("nuevo_turno"):
        st.markdown("#### Agendar nuevo turno")
        c1, c2 = st.columns(2)
        dt_iso = c1.text_input("Fecha y hora ISO", value="2026-12-10T10:30:00")
        spec = c2.text_input("Especialidad", value="Endocrinología")
        phys = c1.text_input("Médico", value="Dra. Carolina Gómez")
        loc = c2.text_input("Institución / Consultorio", value="Consultorio Integral Belgrano")
        notes = st.text_input("Notas", value="Llevar últimos laboratorios y ecografía.")
        if st.form_submit_button("Guardar turno"):
            store.add_appointment(
                AppointmentRecord(
                    datetime_iso=dt_iso,
                    specialty=spec,
                    physician=phys,
                    location=loc,
                    notes=notes,
                )
            )
            st.success("Turno guardado (idempotente).")
            st.rerun()

with tab_chat:
    st.subheader("Asistente Longitudinal & Ficha Pre-Consulta")
    col_q1, col_q2 = st.columns(2)
    quick_prompt = None
    if col_q1.button("Generar Ficha Pre-Consulta (Skill)", use_container_width=True):
        quick_prompt = (
            "Preparame una ficha pre-consulta completa para llevar a mi próximo turno "
            "de Endocrinología siguiendo el procedimiento oficial."
        )
    if col_q2.button("Ver evolución de TSH y valores alterados", use_container_width=True):
        quick_prompt = "¿Cómo evolucionó mi TSH y qué valores fuera de rango tengo registrados?"

    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Preguntá sobre tus estudios, tendencias o turnos...") or quick_prompt
    if user_input:
        st.session_state.chat_messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)
        with st.chat_message("assistant"):
            with st.spinner("Consultando historia clínica con tools..."):
                res = ask_clinical_agent(
                    query=user_input,
                    settings=settings,
                    store=store,
                    provider=provider,
                    model_name=model_name,
                )
            st.markdown(res["answer"])
            if res["guardrail_triggered"]:
                st.caption("Guardrail de seguridad clínica activado.")
        st.session_state.chat_messages.append({"role": "assistant", "content": res["answer"]})
