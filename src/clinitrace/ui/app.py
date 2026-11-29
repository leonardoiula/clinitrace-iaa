"""Frontend liviano en Streamlit para demostrar CliniTrace de punta a punta (multi-paciente).

Tabs:
1. Ingesta & HITL Conversacional (LangGraph interrupt + resume + alerta de cruce de paciente)
2. Historia Clínica & Evolución de Biomarcadores (filtros dinámicos por paciente)
3. Agenda de Turnos & Exportar .ics (aislada por paciente)
4. Asistente Longitudinal & Ficha Pre-Consulta (selectores dinámicos de especialidad y biomarcador)
"""

from __future__ import annotations

import calendar
import html
import re
import shutil
import uuid
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from clinitrace.agent.clinical_agent import ask_clinical_agent
from clinitrace.config import PROJECT_ROOT, get_settings
from clinitrace.data.folder_scanner import scan_clinical_folder
from clinitrace.data.pdf_loader import extract_text_from_pdf, load_raw_document
from clinitrace.data.synthetic import load_split
from clinitrace.pipeline.ingestion_graph import build_ingestion_graph
from clinitrace.schemas import (
    AppointmentRecord,
    ClinicalDocumentRecord,
    DocumentCategory,
    RawDocument,
)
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
if "chat_messages_by_patient" not in st.session_state:
    st.session_state.chat_messages_by_patient = {}

settings = get_settings()
store = _get_store()

with st.sidebar:
    st.header("Paciente Activo")
    patients = store.list_patients()
    patient_ids = [p["patient_id"] for p in patients]
    patient_labels = {
        p["patient_id"]: f"{p['display_name']} ({p['docs_count']} estudios)"
        for p in patients
    }
    active_patient_id = st.selectbox(
        "Seleccioná el historial",
        options=patient_ids,
        format_func=lambda pid: patient_labels[pid],
    )
    active_patient = next(p for p in patients if p["patient_id"] == active_patient_id)

    with st.expander("+ Crear nuevo perfil de paciente"):
        new_name = st.text_input("Nombre del paciente", placeholder="Ej. Juan Pérez")
        new_notes = st.text_input("Nota breve (opcional)", placeholder="Ej. Seguimiento clínica")
        if st.button("Crear paciente", use_container_width=True):
            if new_name.strip():
                slug = "".join(
                    ch if ch.isalnum() else "_" for ch in new_name.strip().lower()
                ).strip("_")
                store.upsert_patient(slug or f"pac_{uuid.uuid4().hex[:6]}", new_name.strip(), new_notes)
                st.success(f"Perfil '{new_name.strip()}' creado.")
                st.rerun()
            else:
                st.warning("Ingresá un nombre para crear el perfil.")

    st.divider()
    st.header("Motor LLM")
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
    st.subheader("Cargar demo sintética")
    if st.button("Cargar 10 estudios sintéticos en este perfil", use_container_width=True):
        ds_dir = PROJECT_ROOT / "data" / "synthetic"
        if (ds_dir / "dev.jsonl").exists():
            docs = load_split(ds_dir, "dev")[:10]
            loaded = 0
            for gt in docs:
                if gt.expected.is_relevant_clinical:
                    store.upsert_document(
                        gt.doc_id,
                        gt.raw_document.filename,
                        gt.raw_document.raw_text,
                        gt.expected,
                        patient_id=active_patient_id,
                    )
                    loaded += 1
            st.success(f"Se cargaron {loaded} estudios en '{active_patient['display_name']}'.")
            st.rerun()
        else:
            st.error("Primero corré `python -m clinitrace generate-dataset`.")

# Metadatos dinámicos del paciente activo
distinct_analytes = store.list_distinct_analytes(patient_id=active_patient_id)
distinct_specialties = store.list_distinct_specialties(patient_id=active_patient_id)
patient_docs = store.search_documents(limit=200, patient_id=active_patient_id)
patient_appts = store.list_appointments(patient_id=active_patient_id)

st.title("CliniTrace — Historia Clínica Longitudinal Agéntica")
st.info(
    f"**Paciente activo:** {active_patient['display_name']} (`{active_patient_id}`) · "
    f"**{len(patient_docs)}** estudios · **{len(distinct_analytes)}** biomarcadores · "
    f"**{len(patient_appts)}** turnos · *Aviso: No diagnostica ni prescribe tratamientos.*"
)

tab_ingest, tab_history, tab_calendar, tab_chat = st.tabs(
    [
        "1. Ingesta & HITL",
        "2. Historia Clínica & Tendencias",
        "3. Agenda de Turnos (.ics)",
        "4. Asistente & Ficha Pre-Consulta",
    ]
)

with tab_ingest:
    st.subheader(f"Ingestar estudios clínicos para: {active_patient['display_name']}")
    ingest_mode = st.radio(
        "Modo de ingesta",
        options=["Archivo individual / texto", "Carpeta local en lote (con detección de no procesables)"],
        horizontal=True,
    )

    if ingest_mode.startswith("Carpeta"):
        default_folder = str((PROJECT_ROOT / "data" / "synthetic" / "pdfs" / "dev").resolve())
        col_f1, col_f2 = st.columns([4, 1])
        folder_input = col_f1.text_input(
            "Ruta de la carpeta local con estudios descargados",
            value=default_folder,
            help="Ej. carpeta donde bajaste PDFs, TXT, ZIP de imágenes médicas, etc.",
        )
        recursive_scan = col_f2.checkbox("Subcarpetas", value=False)

        if st.button("Escanear carpeta", type="primary"):
            try:
                scan = scan_clinical_folder(Path(folder_input), recursive=recursive_scan)
                st.session_state["last_folder_scan"] = scan.model_dump()
            except Exception as exc:
                st.error(str(exc))

        scan_data = st.session_state.get("last_folder_scan")
        if scan_data:
            proc_list = scan_data["processable"]
            unsup_list = scan_data["unsupported"]
            st.info(
                f"**Carpeta escaneada:** `{scan_data['folder']}` · "
                f"**{len(proc_list)}** procesables por LLM · "
                f"**{len(unsup_list)}** no procesables (adjuntos binarios/imágenes)"
            )

            c_proc, c_unsup = st.columns(2)
            with c_proc:
                st.markdown("##### Documentos procesables (`.pdf`, `.txt`, `.md`, `.eml`)")
                if proc_list:
                    st.dataframe(
                        pd.DataFrame(proc_list)[["filename", "extension", "size_kb", "modified_date"]],
                        use_container_width=True,
                        hide_index=True,
                    )
                    max_batch = st.number_input(
                        "Máximo de archivos a procesar en esta corrida",
                        min_value=1,
                        max_value=max(1, len(proc_list)),
                        value=min(5, len(proc_list)),
                    )
                    if st.button(
                        f"Procesar {int(max_batch)} archivo(s) con el Grafo Agéntico",
                        type="primary",
                        use_container_width=True,
                    ):
                        vault_dir = PROJECT_ROOT / "data" / "runtime" / "vault" / active_patient_id
                        vault_dir.mkdir(parents=True, exist_ok=True)
                        graph = build_ingestion_graph(
                            settings=settings,
                            provider=provider,
                            model_name=model_name,
                            store=store,
                            checkpointer=st.session_state.checkpointer,
                            patient_id=active_patient_id,
                            expected_patient_name=active_patient["display_name"],
                        )
                        bar = st.progress(0, text="Iniciando ingesta en lote...")
                        ok_count = 0
                        err_msgs: list[str] = []
                        to_run = proc_list[: int(max_batch)]
                        for idx, fitem in enumerate(to_run, start=1):
                            bar.progress(idx / len(to_run), text=f"[{idx}/{len(to_run)}] {fitem['filename']}...")
                            try:
                                src_path = Path(fitem["path"])
                                new_did = f"batch_{uuid.uuid4().hex[:8]}"
                                dst_path = vault_dir / f"{new_did}_{src_path.name}"
                                shutil.copy2(src_path, dst_path)
                                raw_doc = load_raw_document(dst_path, doc_id=new_did)
                                graph.invoke(
                                    {
                                        "raw_doc": raw_doc,
                                        "hitl_mode": "off",
                                        "input_tokens": 0,
                                        "output_tokens": 0,
                                        "trace_events": [],
                                    },
                                    config={"configurable": {"thread_id": f"batch_{new_did}"}},
                                )
                                ok_count += 1
                            except Exception as exc:
                                err_msgs.append(f"{fitem['filename']}: {exc}")
                        bar.empty()
                        st.success(f"Lote finalizado: {ok_count}/{len(to_run)} documentos procesados y guardados.")
                        if err_msgs:
                            st.warning("Errores: " + " | ".join(err_msgs[:3]))
                        st.rerun()
                else:
                    st.caption("No se encontraron PDFs o archivos de texto procesables en esta carpeta.")

            with c_unsup:
                st.markdown("##### Archivos NO procesados por el modelo (ej. `.zip`, `.dcm`, `.jpg`)")
                if unsup_list:
                    st.dataframe(
                        pd.DataFrame(unsup_list)[["filename", "extension", "size_kb", "reason"]],
                        use_container_width=True,
                        hide_index=True,
                    )
                    if st.button(
                        f"Registrar {len(unsup_list)} archivo(s) como referencia en el historial",
                        use_container_width=True,
                        help="Indexa nombre y ruta original en SQLite sin intentar leer el binario con el LLM.",
                    ):
                        reg_count = 0
                        for fitem in unsup_list:
                            ref_text = (
                                f"ARCHIVO EXTERNO NO PROCESADO POR LLM\n"
                                f"Archivo: {fitem['filename']}\n"
                                f"Ruta original: {fitem['path']}\n"
                                f"Motivo: {fitem['reason']}\n"
                                f"Fecha de modificación: {fitem['modified_date']}"
                            )
                            rec = ClinicalDocumentRecord(
                                category=DocumentCategory.IMAGEN_O_ESTUDIO,
                                study_date=fitem["modified_date"],
                                study_title=f"Adjunto externo: {fitem['filename']}",
                                summary=f"Archivo externo registrado como referencia ({fitem['reason']}).",
                                key_findings=[f"Archivo original disponible en disco: {fitem['filename']}"],
                                overall_confidence=1.0,
                                is_relevant_clinical=True,
                            )
                            store.upsert_document(
                                doc_id=f"ref_{uuid.uuid4().hex[:8]}",
                                filename=fitem["filename"],
                                raw_text=ref_text,
                                record=rec,
                                patient_id=active_patient_id,
                                source_path=fitem["path"],
                            )
                            reg_count += 1
                        st.success(
                            f"Se registraron {reg_count} archivo(s) como referencia trazable en la Historia Clínica."
                        )
                        st.rerun()
                else:
                    st.caption("No se detectaron archivos no procesables en esta carpeta.")

    else:
        uploaded = st.file_uploader("Subí un PDF o TXT", type=["pdf", "txt"])
        pasted_text = st.text_area("O pegá el texto de un estudio / correo médico", height=160)

        raw_text = ""
        filename = "documento_manual.txt"
        saved_source_path: str | None = None
        uploaded_bytes: bytes | None = None
        if uploaded is not None:
            filename = uploaded.name
            uploaded_bytes = uploaded.getvalue()
            if uploaded.name.lower().endswith(".pdf"):
                tmp_pdf = PROJECT_ROOT / "data" / "runtime" / f"_tmp_{uploaded.name}"
                tmp_pdf.parent.mkdir(parents=True, exist_ok=True)
                tmp_pdf.write_bytes(uploaded_bytes)
                raw_text = extract_text_from_pdf(tmp_pdf)
            else:
                raw_text = uploaded_bytes.decode("utf-8", errors="replace")
        elif pasted_text.strip():
            raw_text = pasted_text.strip()

        if st.button("Procesar con Grafo Agéntico", type="primary", disabled=not raw_text):
            new_doc_id = f"doc_{uuid.uuid4().hex[:8]}"
            vault_dir = PROJECT_ROOT / "data" / "runtime" / "vault" / active_patient_id
            vault_dir.mkdir(parents=True, exist_ok=True)
            vault_file = vault_dir / f"{new_doc_id}_{filename}"
            if uploaded_bytes is not None:
                vault_file.write_bytes(uploaded_bytes)
            else:
                vault_file.write_text(raw_text, encoding="utf-8")
            saved_source_path = str(vault_file.resolve())

            thread_id = f"ui_{active_patient_id}_{uuid.uuid4().hex[:8]}"
            raw_doc = RawDocument(
                doc_id=new_doc_id,
                filename=filename,
                raw_text=raw_text,
                source_channel="pdf" if filename.lower().endswith(".pdf") else "email_text",
                source_path=saved_source_path,
            )
            graph = build_ingestion_graph(
                settings=settings,
                provider=provider,
                model_name=model_name,
                store=store,
                checkpointer=st.session_state.checkpointer,
                patient_id=active_patient_id,
                expected_patient_name=active_patient["display_name"],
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
                    "patient_id": active_patient_id,
                    "patient_name": active_patient["display_name"],
                    "provider": provider,
                    "model_name": model_name,
                    "payload": result["__interrupt__"][0].value,
                }
                st.warning("El agente pausó para confirmación/contexto humano (`interrupt`).")
            else:
                st.session_state.pending_hitl = None
                st.success(
                    f"Documento guardado en '{active_patient['display_name']}' "
                    f"({result['record'].category.value}). "
                    f"Grounding: {result['verification'].grounding_rate:.0%}"
                )
                st.json(result["record"].model_dump(mode="json"))

        if st.session_state.pending_hitl and st.session_state.pending_hitl["patient_id"] == active_patient_id:
            pending = st.session_state.pending_hitl
            payload = pending["payload"]
            st.warning("**Motivos de pausa HITL:** " + " | ".join(payload.get("reasons", [])))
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
                    patient_id=pending["patient_id"],
                    expected_patient_name=pending["patient_name"],
                )
                resumed = graph.invoke(
                    Command(resume=user_reply or "OK"),
                    config={"configurable": {"thread_id": pending["thread_id"]}},
                )
                st.session_state.pending_hitl = None
                st.success("Metadata incorporada y registro persistido en SQLite.")
                st.json(resumed["record"].model_dump(mode="json"))

with tab_history:
    st.subheader(f"Historia Clínica Longitudinal — {active_patient['display_name']}")
    if not patient_docs:
        st.info(
            f"Todavía no hay estudios cargados para '{active_patient['display_name']}'. "
            "Usá la pestaña 1 o el botón lateral de demo."
        )
    else:
        spec_filter = st.selectbox(
            "Filtrar estudios por especialidad",
            options=["Todas"] + distinct_specialties,
        )
        filtered_docs = (
            patient_docs
            if spec_filter == "Todas"
            else [d for d in patient_docs if d.get("specialty") == spec_filter]
        )
        # Enriquecer cada documento con resumen compacto de analitos/hallazgos linkeados
        table_rows = []
        for d in filtered_docs:
            det_row = store.get_document_detail(d["doc_id"], patient_id=active_patient_id)
            labs_row = det_row["lab_results"] if det_row else []
            if labs_row:
                preview_parts = [
                    f"{x['analyte_canonical']}: {x['value_text']}"
                    + (f" ({x['flag'].upper()})" if x["flag"] in ("alto", "bajo") else "")
                    for x in labs_row[:4]
                ]
                if len(labs_row) > 4:
                    preview_parts.append(f"+{len(labs_row) - 4} más")
                linked_summary = " | ".join(preview_parts)
            elif d["key_findings"]:
                linked_summary = f"{len(d['key_findings'])} hallazgo(s): {d['key_findings'][0][:70]}..."
            else:
                linked_summary = d["summary"][:80] if d.get("summary") else "—"

            table_rows.append(
                {
                    "ID": d["doc_id"],
                    "Fecha": d["study_date"],
                    "Categoría": d["category"],
                    "Título": d["study_title"] or d["filename"],
                    "Especialidad": d["specialty"] or "No informado",
                    "Médico": d["ordering_physician"] or "No informado",
                    "Analitos / Hallazgos linkeados": linked_summary,
                    "Archivo": d["filename"],
                }
            )
        df_docs = pd.DataFrame(table_rows)
        st.caption("Tip: hacé clic en cualquier fila de la tabla para abrir su detalle estructurado y texto original abajo.")
        table_event = st.dataframe(
            df_docs,
            use_container_width=True,
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key=f"hist_table_{active_patient_id}",
        )
        selected_rows = table_event.selection.rows if table_event and table_event.selection else []
        clicked_doc_id = (
            filtered_docs[selected_rows[0]]["doc_id"] if selected_rows else None
        )

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Evolución de Biomarcador (dinámico)")
            if distinct_analytes:
                analyte_query = st.selectbox(
                    "Elegí un biomarcador presente en este historial",
                    options=distinct_analytes,
                )
                series = store.get_biomarker_series(analyte_query, patient_id=active_patient_id)
                if series:
                    df_s = pd.DataFrame(series)
                    st.line_chart(df_s.set_index("study_date")["value"])
                    st.dataframe(
                        df_s[["study_date", "value_text", "unit", "ref_text", "flag", "source_quote"]],
                        use_container_width=True,
                    )
            else:
                st.caption("Sin mediciones de laboratorio cargadas para este paciente.")

        with col2:
            st.markdown("#### Valores Fuera de Rango (con cita fuente)")
            alerts = store.get_out_of_range(patient_id=active_patient_id)
            if alerts:
                st.dataframe(
                    pd.DataFrame(alerts)[
                        ["study_date", "analyte_canonical", "value_text", "unit", "flag", "ref_text"]
                    ],
                    use_container_width=True,
                )
            else:
                st.caption("Sin valores fuera de rango registrados.")

        st.divider()
        st.markdown("#### Visor de Documento Original (analitos linkeados + texto médico literal)")
        doc_options = {
            d["doc_id"]: (
                f"{d['study_date'] or 'S/F'} | {d['category']} | "
                f"{d['study_title'] or d['filename']} ({d['doc_id']})"
            )
            for d in filtered_docs
        }
        doc_keys = list(doc_options.keys())
        default_idx = doc_keys.index(clicked_doc_id) if clicked_doc_id in doc_keys else 0
        selected_doc_id = st.selectbox(
            "Estudio seleccionado (podés elegirlo acá o haciendo clic en una fila arriba)",
            options=doc_keys,
            index=default_idx,
            format_func=lambda did: doc_options[did],
            key=f"viewer_doc_{active_patient_id}_{clicked_doc_id or 'none'}",
        )
        if selected_doc_id:
            detail = store.get_document_detail(selected_doc_id, patient_id=active_patient_id)
            if detail:
                c_meta, c_dl = st.columns([3, 1])
                c_meta.caption(
                    f"**ID:** `{detail['doc_id']}` · **Archivo:** `{detail['filename']}` · "
                    f"**Ruta original:** `{detail.get('source_path') or 'Guardado en SQLite (texto sintético/manual)'}`"
                )
                src_p = Path(detail["source_path"]) if detail.get("source_path") else None
                if src_p and src_p.exists():
                    c_dl.download_button(
                        "Descargar archivo original",
                        data=src_p.read_bytes(),
                        file_name=detail["filename"],
                        key=f"dl_orig_{selected_doc_id}",
                    )
                else:
                    c_dl.download_button(
                        "Descargar texto original (.txt)",
                        data=detail["raw_text"].encode("utf-8"),
                        file_name=f"{detail['doc_id']}.txt",
                        mime="text/plain",
                        key=f"dl_txt_{selected_doc_id}",
                    )

                col_struct, col_raw = st.columns(2)
                with col_struct:
                    st.markdown("**Datos estructurados linkeados**")
                    if detail["lab_results"]:
                        st.dataframe(
                            pd.DataFrame(detail["lab_results"])[
                                ["analyte_canonical", "value_text", "unit", "ref_text", "flag"]
                            ],
                            use_container_width=True,
                            hide_index=True,
                        )
                    if detail["key_findings"]:
                        st.markdown("**Hallazgos extraídos:**")
                        for kf in detail["key_findings"]:
                            st.markdown(f"- {kf}")
                    if detail["recommended_followups"]:
                        st.markdown("**Seguimiento / indicaciones del documento:**")
                        for fu in detail["recommended_followups"]:
                            st.markdown(f"- {fu}")
                    if not detail["lab_results"] and not detail["key_findings"]:
                        st.caption(detail.get("summary") or "Sin ítems estructurados adicionales.")
                with col_raw:
                    st.markdown("**Texto médico original íntegro**")
                    st.text_area(
                        "Texto original",
                        value=detail["raw_text"],
                        height=260,
                        disabled=True,
                        label_visibility="collapsed",
                        key=f"raw_view_{selected_doc_id}",
                    )

with tab_calendar:
    st.subheader(f"Agenda de Turnos Médicos — {active_patient['display_name']}")

    # Parsear fechas disponibles para centrar el calendario en un mes con turnos o el actual
    appt_by_date: dict[str, list[dict]] = {}
    parsed_years: set[int] = {date.today().year}
    default_ym = (date.today().year, date.today().month)
    for ap in patient_appts:
        try:
            dt_obj = datetime.fromisoformat(ap["datetime_iso"])
            day_key = dt_obj.strftime("%Y-%m-%d")
            appt_by_date.setdefault(day_key, []).append(ap)
            parsed_years.add(dt_obj.year)
        except ValueError:
            continue

    if appt_by_date:
        # Centrar en el próximo turno >= hoy, o el último registrado
        today_key = date.today().isoformat()
        upcoming = sorted(k for k in appt_by_date if k >= today_key)
        anchor_key = upcoming[0] if upcoming else sorted(appt_by_date)[-1]
        default_ym = (int(anchor_key[:4]), int(anchor_key[5:7]))

    MONTHS_ES_UI = [
        "Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio",
        "Julio", "Agosto", "Septiembre", "Octubre", "Noviembre", "Diciembre",
    ]
    c_cal_nav1, c_cal_nav2, c_cal_nav3 = st.columns([1.4, 1, 2.2])
    year_choices = sorted(parsed_years | {date.today().year, date.today().year + 1})
    sel_year = c_cal_nav2.selectbox(
        "Año",
        options=year_choices,
        index=year_choices.index(default_ym[0]),
        key=f"cal_year_{active_patient_id}",
    )
    sel_month = c_cal_nav1.selectbox(
        "Mes",
        options=list(range(1, 13)),
        index=default_ym[1] - 1,
        format_func=lambda m: MONTHS_ES_UI[m - 1],
        key=f"cal_month_{active_patient_id}",
    )
    c_cal_nav3.markdown(
        "<div style='padding-top:28px;font-size:12px;color:#475569;'>"
        "<span style='background:#0D9488;color:#fff;padding:2px 7px;border-radius:4px;'>Pendiente</span> &nbsp;"
        "<span style='background:#64748B;color:#fff;padding:2px 7px;border-radius:4px;'>Realizado / Pasado</span> &nbsp;"
        "<span style='background:#DC2626;color:#fff;padding:2px 7px;border-radius:4px;'>Cancelado</span>"
        "</div>",
        unsafe_allow_html=True,
    )

    # Render de grilla mensual HTML
    cal_weeks = calendar.monthcalendar(sel_year, sel_month)
    today_iso = date.today().isoformat()
    grid_html = [
        "<table style='width:100%;border-collapse:collapse;table-layout:fixed;font-family:sans-serif;'>",
        "<thead><tr style='background:#0F172A;color:#fff;text-align:center;'>",
        "".join(f"<th style='padding:6px;border:1px solid #CBD5E1;'>{d}</th>" for d in ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]),
        "</tr></thead><tbody>",
    ]
    for week in cal_weeks:
        grid_html.append("<tr>")
        for day_num in week:
            if day_num == 0:
                grid_html.append("<td style='height:82px;background:#F1F5F9;border:1px solid #CBD5E1;'></td>")
                continue
            d_iso = f"{sel_year:04d}-{sel_month:02d}-{day_num:02d}"
            day_appts = appt_by_date.get(d_iso, [])
            cell_bg = "#F0FDFA" if d_iso == today_iso else "#FFFFFF"
            badges = []
            for ap in day_appts:
                hhmm = ap["datetime_iso"][11:16]
                status = ap.get("status", "pendiente")
                if status == "cancelado":
                    bcol = "#DC2626"
                elif status == "realizado" or d_iso < today_iso:
                    bcol = "#64748B"
                else:
                    bcol = "#0D9488"
                label = html.escape(f"{hhmm} {ap['specialty']}")
                phys_tip = html.escape(ap.get("physician") or "")
                badges.append(
                    f"<div title='{phys_tip}' style='background:{bcol};color:#fff;font-size:11px;"
                    f"padding:2px 4px;margin-top:3px;border-radius:4px;overflow:hidden;"
                    f"text-overflow:ellipsis;white-space:nowrap;'>{label}</div>"
                )
            grid_html.append(
                f"<td style='height:82px;vertical-align:top;padding:4px;background:{cell_bg};"
                f"border:1px solid #CBD5E1;'><div style='font-weight:bold;font-size:12px;color:#0F172A;'>"
                f"{day_num}</div>{''.join(badges)}</td>"
            )
        grid_html.append("</tr>")
    grid_html.append("</tbody></table>")
    st.markdown("".join(grid_html), unsafe_allow_html=True)

    st.divider()
    col_tbl, col_form = st.columns([1.4, 1])
    with col_tbl:
        st.markdown("#### Listado de turnos y exportación")
        if patient_appts:
            st.dataframe(
                pd.DataFrame(patient_appts)[
                    ["datetime_iso", "specialty", "physician", "location", "status"]
                ],
                use_container_width=True,
                hide_index=True,
            )
            ics_path = store.export_appointments_ics(
                PROJECT_ROOT / "data" / "runtime" / f"turnos_{active_patient_id}.ics",
                patient_id=active_patient_id,
            )
            st.download_button(
                "Descargar agenda (.ics para Google/Apple Calendar)",
                data=ics_path.read_bytes(),
                file_name=f"turnos_{active_patient_id}.ics",
                mime="text/calendar",
            )
        else:
            st.info(f"No hay turnos agendados para '{active_patient['display_name']}'.")

    with col_form:
        with st.form("nuevo_turno"):
            st.markdown("#### Agendar nuevo turno")
            sel_date = st.date_input("Fecha del turno", value=date(sel_year, sel_month, 15))
            sel_time = st.text_input("Hora (HH:MM)", value="10:30")
            spec = st.text_input(
                "Especialidad",
                value=distinct_specialties[0] if distinct_specialties else "Clínica Médica",
            )
            phys = st.text_input("Médico", value="")
            loc = st.text_input("Institución / Consultorio", value="")
            notes = st.text_input("Notas", value="Llevar últimos laboratorios y estudios previos.")
            status_val = st.selectbox("Estado", options=["pendiente", "realizado", "cancelado"])
            if st.form_submit_button("Guardar turno", type="primary", use_container_width=True):
                hhmm_clean = sel_time.strip() if re.match(r"^\d{2}:\d{2}$", sel_time.strip()) else "10:00"
                dt_iso = f"{sel_date.isoformat()}T{hhmm_clean}:00"
                store.add_appointment(
                    AppointmentRecord(
                        datetime_iso=dt_iso,
                        specialty=spec,
                        physician=phys or None,
                        location=loc or None,
                        notes=notes or None,
                        status=status_val,  # type: ignore[arg-type]
                    ),
                    patient_id=active_patient_id,
                )
                st.success(f"Turno guardado para el {sel_date.isoformat()} {hhmm_clean} (idempotente).")
                st.rerun()

with tab_chat:
    st.subheader(f"Asistente Longitudinal & Ficha Pre-Consulta — {active_patient['display_name']}")

    col_ficha, col_bio = st.columns(2)
    quick_prompt = None

    with col_ficha:
        st.markdown("**1. Generar Ficha Pre-Consulta (Skill oficial)**")
        spec_options = (
            ["General (todas las especialidades)"]
            + distinct_specialties
            + ["Otra especialidad (escribir)..."]
        )
        chosen_spec = st.selectbox(
            "Especialidad para la ficha",
            options=spec_options,
            key=f"ficha_spec_{active_patient_id}",
        )
        custom_spec = ""
        if chosen_spec == "Otra especialidad (escribir)...":
            custom_spec = st.text_input(
                "Escribí la especialidad",
                placeholder="Ej. Neurología, Reumatología",
                key=f"ficha_custom_{active_patient_id}",
            )
        if st.button("Generar Ficha Pre-Consulta", use_container_width=True, type="primary"):
            if chosen_spec == "General (todas las especialidades)":
                quick_prompt = (
                    "Preparame una ficha pre-consulta general (cubriendo todas las especialidades "
                    "y los últimos 6 meses de estudios) siguiendo el procedimiento oficial."
                )
            else:
                target_spec = custom_spec.strip() if chosen_spec.startswith("Otra") else chosen_spec
                if target_spec:
                    quick_prompt = (
                        f"Preparame una ficha pre-consulta completa para llevar a mi consulta "
                        f"de {target_spec} siguiendo el procedimiento oficial."
                    )
                else:
                    st.warning("Escribí el nombre de la especialidad.")

    with col_bio:
        st.markdown("**2. Consultar Evolución de un Biomarcador**")
        if distinct_analytes:
            chosen_analyte = st.selectbox(
                "Biomarcador presente en el historial",
                options=distinct_analytes,
                key=f"chat_analyte_{active_patient_id}",
            )
            if st.button(f"Analizar evolución de {chosen_analyte}", use_container_width=True):
                quick_prompt = (
                    f"¿Cómo evolucionó mi {chosen_analyte} a lo largo del tiempo? "
                    "Mostrame fechas, valores, unidades, cambios y si estuvo fuera de rango."
                )
        else:
            st.caption("Cargá al menos un laboratorio para habilitar consultas rápidas de biomarcadores.")

    st.divider()
    chat_history = st.session_state.chat_messages_by_patient.setdefault(active_patient_id, [])
    valid_doc_ids = {d["doc_id"] for d in patient_docs}
    for msg_idx, msg in enumerate(chat_history):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                cited_ids = [
                    did
                    for did in dict.fromkeys(re.findall(r"\b[a-z]+_[a-z0-9_]+\b", msg["content"]))
                    if did in valid_doc_ids
                ]
                if cited_ids:
                    with st.expander(f"Documentos originales citados ({len(cited_ids)})"):
                        for cid in cited_ids:
                            det = store.get_document_detail(cid, patient_id=active_patient_id)
                            if not det:
                                continue
                            st.markdown(
                                f"**`{cid}`** — {det['study_date'] or 'S/F'} · {det['study_title'] or det['filename']} "
                                f"(`{det.get('source_path') or det['filename']}`)"
                            )
                            st.code(det["raw_text"][:1500], language=None)
                            sp = Path(det["source_path"]) if det.get("source_path") else None
                            dl_bytes = sp.read_bytes() if (sp and sp.exists()) else det["raw_text"].encode("utf-8")
                            dl_name = det["filename"] if (sp and sp.exists()) else f"{cid}.txt"
                            st.download_button(
                                f"Descargar {dl_name}",
                                data=dl_bytes,
                                file_name=dl_name,
                                key=f"chat_dl_{msg_idx}_{cid}",
                            )

    user_input = (
        st.chat_input(f"Preguntá sobre el historial de {active_patient['display_name']}...")
        or quick_prompt
    )
    if user_input:
        chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)
        with st.chat_message("assistant"):
            with st.spinner("Consultando historia clínica del paciente activo con tools..."):
                res = ask_clinical_agent(
                    query=user_input,
                    settings=settings,
                    store=store,
                    provider=provider,
                    model_name=model_name,
                    patient_id=active_patient_id,
                )
            st.markdown(res["answer"])
            if res["guardrail_triggered"]:
                st.caption("Guardrail de seguridad clínica activado.")
        chat_history.append({"role": "assistant", "content": res["answer"]})
