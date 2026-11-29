"""Tools con contratos estrictos y manejo de errores accionables para el Agente Longitudinal."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from clinitrace.config import PROJECT_ROOT
from clinitrace.schemas import AppointmentRecord
from clinitrace.storage import ClinicalStore


class SearchStudiesInput(BaseModel):
    category: Literal[
        "laboratorio",
        "imagen_o_estudio",
        "consulta_medica",
        "turno_o_administrativo",
    ] | None = Field(default=None, description="Categoría de estudio a filtrar.")
    specialty: str | None = Field(
        default=None, description="Especialidad médica (ej. Endocrinología, Hematología)."
    )
    physician: str | None = Field(default=None, description="Nombre parcial del médico.")
    date_from: str | None = Field(default=None, description="Fecha mínima ISO YYYY-MM-DD.")
    date_to: str | None = Field(default=None, description="Fecha máxima ISO YYYY-MM-DD.")


class BiomarkerInput(BaseModel):
    analyte: str = Field(
        ...,
        description="Nombre del biomarcador o sinónimo (ej. TSH, Tirotrofina, Ferritina, Vitamina D).",
    )


class OutOfRangeInput(BaseModel):
    date_from: str | None = Field(
        default=None, description="Filtrar valores alterados desde fecha ISO YYYY-MM-DD."
    )


class DocumentDetailInput(BaseModel):
    doc_id: str = Field(
        ...,
        description="ID exacto del documento clínico (ej. dev_img_017) para recuperar su texto médico literal y ruta de archivo original.",
    )


class ManageAppointmentsInput(BaseModel):
    accion: Literal["listar", "agendar", "vincular", "exportar_ics"] = Field(
        ..., description="Acción a ejecutar sobre la agenda médica."
    )
    datetime_iso: str | None = Field(
        default=None, description="Fecha/hora ISO YYYY-MM-DDTHH:MM:00 (requerida para 'agendar')."
    )
    specialty: str | None = Field(
        default=None, description="Especialidad médica (requerida para 'agendar')."
    )
    physician: str | None = Field(default=None, description="Profesional del turno.")
    location: str | None = Field(default=None, description="Centro o consultorio.")
    notes: str | None = Field(default=None, description="Notas o estudios a llevar.")
    appointment_id: str | None = Field(
        default=None, description="ID del turno (requerido para 'vincular')."
    )
    doc_id: str | None = Field(
        default=None, description="ID del documento clínico (requerido para 'vincular')."
    )


def build_clinical_tools(
    store: ClinicalStore,
    ics_output_path: Path | None = None,
    patient_id: str = "default",
) -> list:
    """Construye el catálogo de tools enlazadas a la base clínica SQLite del paciente activo."""
    ics_path = ics_output_path or (
        PROJECT_ROOT / "data" / "runtime" / f"turnos_{patient_id}.ics"
    )

    @tool("buscar_estudios", args_schema=SearchStudiesInput)
    def buscar_estudios(
        category: str | None = None,
        specialty: str | None = None,
        physician: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> str:
        """Busca estudios médicos, imágenes, consultas o turnos en la historia clínica del paciente activo."""
        docs = store.search_documents(
            category=category,
            specialty=specialty,
            physician=physician,
            date_from=date_from,
            date_to=date_to,
            patient_id=patient_id,
        )
        if not docs:
            return json.dumps(
                {
                    "count": 0,
                    "results": [],
                    "hint": (
                        "No se encontraron estudios con esos filtros. "
                        "Probá relajar 'specialty', 'physician' o el rango de fechas."
                    ),
                },
                ensure_ascii=False,
            )
        return json.dumps({"count": len(docs), "results": docs}, ensure_ascii=False)

    @tool("evolucion_biomarcador", args_schema=BiomarkerInput)
    def evolucion_biomarcador(analyte: str) -> str:
        """Obtiene la serie cronológica normalizada de un biomarcador de laboratorio con deltas y citas."""
        series = store.get_biomarker_series(analyte, patient_id=patient_id)
        if not series:
            return json.dumps(
                {
                    "analyte": analyte,
                    "count": 0,
                    "series": [],
                    "hint": (
                        f"No se encontraron mediciones para '{analyte}'. "
                        "Usá buscar_estudios(category='laboratorio') para ver qué estudios existen."
                    ),
                },
                ensure_ascii=False,
            )
        enriched = []
        prev_val: float | None = None
        for row in series:
            val = row.get("value")
            delta = round(val - prev_val, 3) if (val is not None and prev_val is not None) else None
            if val is not None:
                prev_val = val
            enriched.append({**row, "delta_vs_anterior": delta})
        return json.dumps(
            {
                "analyte_canonical": series[0]["analyte_canonical"],
                "count": len(enriched),
                "series": enriched,
            },
            ensure_ascii=False,
        )

    @tool("listar_fuera_de_rango", args_schema=OutOfRangeInput)
    def listar_fuera_de_rango(date_from: str | None = None) -> str:
        """Lista todos los resultados de laboratorio marcados como alto o bajo respecto a su referencia."""
        rows = store.get_out_of_range(date_from=date_from, patient_id=patient_id)
        return json.dumps({"count": len(rows), "alerts": rows}, ensure_ascii=False)

    @tool("gestionar_turnos", args_schema=ManageAppointmentsInput)
    def gestionar_turnos(
        accion: Literal["listar", "agendar", "vincular", "exportar_ics"],
        datetime_iso: str | None = None,
        specialty: str | None = None,
        physician: str | None = None,
        location: str | None = None,
        notes: str | None = None,
        appointment_id: str | None = None,
        doc_id: str | None = None,
    ) -> str:
        """Lista, agenda (idempotente), vincula estudios o exporta a .ics los turnos médicos."""
        if accion == "listar":
            appts = store.list_appointments(patient_id=patient_id)
            return json.dumps({"count": len(appts), "appointments": appts}, ensure_ascii=False)

        if accion == "agendar":
            if not datetime_iso or not specialty:
                return json.dumps(
                    {
                        "error": "Para 'agendar' se requieren 'datetime_iso' (YYYY-MM-DDTHH:MM:00) y 'specialty'."
                    },
                    ensure_ascii=False,
                )
            appt_id = store.add_appointment(
                AppointmentRecord(
                    datetime_iso=datetime_iso,
                    specialty=specialty,
                    physician=physician,
                    location=location,
                    notes=notes,
                ),
                patient_id=patient_id,
            )
            return json.dumps({"status": "ok", "appointment_id": appt_id}, ensure_ascii=False)

        if accion == "vincular":
            if not appointment_id or not doc_id:
                return json.dumps(
                    {"error": "Para 'vincular' se requieren 'appointment_id' y 'doc_id'."},
                    ensure_ascii=False,
                )
            ok = store.link_document_to_appointment(appointment_id, doc_id, patient_id=patient_id)
            return json.dumps(
                {"status": "ok" if ok else "not_found", "appointment_id": appointment_id, "doc_id": doc_id},
                ensure_ascii=False,
            )

        exported = store.export_appointments_ics(ics_path, patient_id=patient_id)
        return json.dumps({"status": "ok", "ics_path": str(exported)}, ensure_ascii=False)

    @tool("obtener_documento_original", args_schema=DocumentDetailInput)
    def obtener_documento_original(doc_id: str) -> str:
        """Recupera el texto médico original íntegro (palabras exactas del profesional/informe) y la ruta del archivo fuente."""
        detail = store.get_document_detail(doc_id=doc_id, patient_id=patient_id)
        if not detail:
            return json.dumps(
                {
                    "error": f"No se encontró el documento '{doc_id}' para el paciente activo.",
                    "hint": "Usá buscar_estudios() primero para obtener los doc_id válidos.",
                },
                ensure_ascii=False,
            )
        return json.dumps(detail, ensure_ascii=False)

    @tool("leer_skill_ficha_preconsulta")
    def leer_skill_ficha_preconsulta() -> str:
        """Carga el procedimiento oficial del Skill 'ficha-preconsulta' cuando el usuario pide un resumen para llevar al médico."""
        skill_path = PROJECT_ROOT / ".agents" / "skills" / "ficha-preconsulta" / "SKILL.md"
        if not skill_path.exists():
            return "Skill ficha-preconsulta no encontrada en .agents/skills/."
        return skill_path.read_text(encoding="utf-8")

    return [
        buscar_estudios,
        evolucion_biomarcador,
        listar_fuera_de_rango,
        gestionar_turnos,
        obtener_documento_original,
        leer_skill_ficha_preconsulta,
    ]
