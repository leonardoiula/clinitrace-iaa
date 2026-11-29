"""Contratos de datos Pydantic v2 para CliniTrace.

Define el contrato estricto input::type -> output::type para ingesta,
verificación determinista de grounding, HITL, historia clínica y agenda.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class DocumentCategory(StrEnum):
    LABORATORIO = "laboratorio"
    IMAGEN_O_ESTUDIO = "imagen_o_estudio"
    CONSULTA_MEDICA = "consulta_medica"
    TURNO_O_ADMINISTRATIVO = "turno_o_administrativo"
    RUIDO_O_IRRELEVANTE = "ruido_o_irrelevante"


class LabFlag(StrEnum):
    NORMAL = "normal"
    ALTO = "alto"
    BAJO = "bajo"
    DESCONOCIDO = "desconocido"


class RawDocument(BaseModel):
    """Documento crudo ingresado desde archivo local, PDF o correo."""

    doc_id: str
    filename: str
    raw_text: str
    source_channel: Literal["pdf", "email_text", "manual", "gmail"] = "pdf"
    received_date: str | None = None
    sender: str | None = None
    source_path: str | None = None


class LabResultItem(BaseModel):
    """Un analito individual extraído de un estudio de laboratorio."""

    analyte_raw: str = Field(..., description="Nombre del analito tal como figura en el informe.")
    analyte_canonical: str = Field(
        ..., description="Nombre normalizado del analito (ej. TSH, Hemoglobina, Glucemia)."
    )
    value: float | None = Field(
        default=None, description="Valor numérico exacto extraído (None si es cualitativo)."
    )
    value_text: str = Field(
        ..., description="Representación textual exacta del resultado (ej. '4.85' o 'Negativo')."
    )
    unit: str | None = Field(default=None, description="Unidad tal como figura en el informe.")
    ref_min: float | None = Field(default=None, description="Límite inferior del rango de referencia.")
    ref_max: float | None = Field(default=None, description="Límite superior del rango de referencia.")
    ref_text: str | None = Field(default=None, description="Texto crudo del rango de referencia.")
    flag: LabFlag = Field(default=LabFlag.DESCONOCIDO)
    source_quote: str = Field(
        ..., description="Fragmento literal copiado del documento que respalda este resultado."
    )
    confidence: float = Field(
        default=0.9, ge=0.0, le=1.0, description="Confianza decimal entre 0.0 y 1.0 (ej. 0.95)."
    )

    @field_validator("flag", mode="before")
    @classmethod
    def coerce_null_flag(cls, v: object) -> object:
        if v is None or v == "":
            return LabFlag.DESCONOCIDO
        return v

    @field_validator("confidence", mode="before")
    @classmethod
    def normalize_confidence_scale(cls, v: object) -> object:
        if v is None:
            return 0.9
        if isinstance(v, (int, float)) and 1.0 < float(v) <= 100.0:
            return round(float(v) / 100.0, 4)
        return v


class ClinicalDocumentRecord(BaseModel):
    """Registro clínico estructurado y trazable a su fuente."""

    category: DocumentCategory
    patient_name: str | None = Field(
        default=None, description="Nombre completo del paciente si figura en el documento."
    )
    study_date: str | None = Field(
        default=None, description="Fecha del estudio o consulta en formato ISO YYYY-MM-DD."
    )
    provider_name: str | None = Field(
        default=None, description="Laboratorio, hospital o centro de diagnóstico."
    )
    specialty: str | None = Field(
        default=None, description="Especialidad médica (ej. Endocrinología, Clínica Médica)."
    )
    ordering_physician: str | None = Field(
        default=None, description="Médico solicitante o tratante."
    )
    study_title: str | None = Field(
        default=None, description="Título o tipo de estudio (ej. Perfil Tiroideo, Ecografía Tiroidea)."
    )
    summary: str = Field(
        default="",
        description="Resumen estrictamente factual sin diagnósticos ni prescripciones propias.",
    )
    lab_results: list[LabResultItem] = Field(default_factory=list)
    key_findings: list[str] = Field(
        default_factory=list,
        description="Hallazgos textuales literales o fieles (en imágenes/consultas).",
    )
    recommended_followups: list[str] = Field(
        default_factory=list,
        description="Estudios solicitados o controles mencionados explícitamente por el médico.",
    )
    appointment_datetime: str | None = Field(
        default=None, description="Fecha y hora del turno en ISO si es un documento de turno."
    )
    missing_metadata: list[str] = Field(
        default_factory=list,
        description="Lista de campos útiles ausentes en el documento (ej. specialty, ordering_physician).",
    )
    overall_confidence: float = Field(
        default=0.9, ge=0.0, le=1.0, description="Confianza global decimal entre 0.0 y 1.0 (ej. 0.95)."
    )
    is_relevant_clinical: bool = Field(
        default=True, description="False si el documento es ruido/promoción/factura sin datos clínicos."
    )

    @field_validator("summary", mode="before")
    @classmethod
    def coerce_null_summary(cls, v: object) -> object:
        return "" if v is None else v

    @field_validator(
        "lab_results",
        "key_findings",
        "recommended_followups",
        "missing_metadata",
        mode="before",
    )
    @classmethod
    def coerce_null_lists(cls, v: object) -> object:
        return [] if v is None else v

    @field_validator("overall_confidence", mode="before")
    @classmethod
    def normalize_overall_confidence_scale(cls, v: object) -> object:
        if v is None:
            return 0.9
        if isinstance(v, (int, float)) and 1.0 < float(v) <= 100.0:
            return round(float(v) / 100.0, 4)
        return v

    @field_validator("study_date")
    @classmethod
    def validate_iso_date(cls, v: str | None) -> str | None:
        if v is None or v == "":
            return None
        date.fromisoformat(v)
        return v


class VerificationIssue(BaseModel):
    """Error o advertencia detectada por el sensor determinista."""

    severity: Literal["error", "warning"]
    field: str
    message: str


class VerificationReport(BaseModel):
    """Resultado de la verificación determinista sobre un ClinicalDocumentRecord."""

    passed: bool
    issues: list[VerificationIssue] = Field(default_factory=list)
    grounding_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    needs_hitl: bool = False
    hitl_reasons: list[str] = Field(default_factory=list)


class ExtractionOutput(BaseModel):
    """Salida completa del pipeline de ingesta para un documento."""

    doc_id: str
    document_hash: str
    record: ClinicalDocumentRecord
    verification: VerificationReport
    retries_used: int = 0
    hitl_applied: bool = False
    model_used: str = ""
    latency_seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0


class GroundTruthDocument(BaseModel):
    """Caso etiquetado del benchmark sintético con su verdad terreno exacta."""

    doc_id: str
    split: Literal["dev", "test"]
    template_style: str
    has_ocr_noise: bool = False
    has_missing_metadata: bool = False
    raw_document: RawDocument
    expected: ClinicalDocumentRecord
    simulated_user_context: str | None = Field(
        default=None,
        description="Respuesta simulada del paciente para evaluar HITL de forma reproducible.",
    )


class AppointmentRecord(BaseModel):
    """Turno médico registrado en la agenda local."""

    appointment_id: str | None = None
    datetime_iso: str
    specialty: str
    physician: str | None = None
    location: str | None = None
    notes: str | None = None
    linked_doc_ids: list[str] = Field(default_factory=list)
    status: Literal["pendiente", "realizado", "cancelado"] = "pendiente"
