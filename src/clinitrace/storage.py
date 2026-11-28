"""Almacenamiento SQLite idempotente para Historia Clínica Longitudinal y Agenda de Turnos."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from clinitrace.normalization import canonicalize_analyte
from clinitrace.schemas import (
    AppointmentRecord,
    ClinicalDocumentRecord,
    DocumentCategory,
)


def compute_document_hash(raw_text: str) -> str:
    return hashlib.sha256(raw_text.strip().encode("utf-8")).hexdigest()


class ClinicalStore:
    """Repositorio SQLite idempotente para documentos, biomarcadores y turnos."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    document_hash TEXT UNIQUE NOT NULL,
                    filename TEXT NOT NULL,
                    category TEXT NOT NULL,
                    study_date TEXT,
                    provider_name TEXT,
                    specialty TEXT,
                    ordering_physician TEXT,
                    study_title TEXT,
                    summary TEXT,
                    key_findings_json TEXT NOT NULL,
                    followups_json TEXT NOT NULL,
                    raw_text TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS lab_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id TEXT NOT NULL,
                    study_date TEXT,
                    analyte_raw TEXT NOT NULL,
                    analyte_canonical TEXT NOT NULL,
                    value REAL,
                    value_text TEXT NOT NULL,
                    unit TEXT,
                    ref_min REAL,
                    ref_max REAL,
                    ref_text TEXT,
                    flag TEXT NOT NULL,
                    source_quote TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_lab_analyte_date
                    ON lab_results (analyte_canonical, study_date);

                CREATE TABLE IF NOT EXISTS appointments (
                    appointment_id TEXT PRIMARY KEY,
                    datetime_iso TEXT NOT NULL,
                    specialty TEXT NOT NULL,
                    physician TEXT,
                    location TEXT,
                    notes TEXT,
                    linked_doc_ids_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pendiente',
                    UNIQUE(datetime_iso, specialty, physician)
                );
                """
            )

    def upsert_document(
        self,
        doc_id: str,
        filename: str,
        raw_text: str,
        record: ClinicalDocumentRecord,
    ) -> tuple[str, bool]:
        """Persiste un documento clínico de forma idempotente por document_hash.

        Retorna (doc_id_persistido, created_bool). Si el hash ya existe, actualiza
        metadata/resultados sin duplicar registros.
        """
        doc_hash = compute_document_hash(raw_text)
        now_iso = datetime.now().isoformat(timespec="seconds")

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT doc_id FROM documents WHERE document_hash = ?",
                (doc_hash,),
            ).fetchone()

            created = existing is None
            effective_doc_id = existing["doc_id"] if existing else doc_id

            if created:
                conn.execute(
                    """
                    INSERT INTO documents (
                        doc_id, document_hash, filename, category, study_date,
                        provider_name, specialty, ordering_physician, study_title,
                        summary, key_findings_json, followups_json, raw_text, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        effective_doc_id,
                        doc_hash,
                        filename,
                        record.category.value,
                        record.study_date,
                        record.provider_name,
                        record.specialty,
                        record.ordering_physician,
                        record.study_title,
                        record.summary,
                        json.dumps(record.key_findings, ensure_ascii=False),
                        json.dumps(record.recommended_followups, ensure_ascii=False),
                        raw_text,
                        now_iso,
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE documents SET
                        category = ?, study_date = ?, provider_name = ?, specialty = ?,
                        ordering_physician = ?, study_title = ?, summary = ?,
                        key_findings_json = ?, followups_json = ?
                    WHERE doc_id = ?
                    """,
                    (
                        record.category.value,
                        record.study_date,
                        record.provider_name,
                        record.specialty,
                        record.ordering_physician,
                        record.study_title,
                        record.summary,
                        json.dumps(record.key_findings, ensure_ascii=False),
                        json.dumps(record.recommended_followups, ensure_ascii=False),
                        effective_doc_id,
                    ),
                )
                conn.execute("DELETE FROM lab_results WHERE doc_id = ?", (effective_doc_id,))

            for item in record.lab_results:
                conn.execute(
                    """
                    INSERT INTO lab_results (
                        doc_id, study_date, analyte_raw, analyte_canonical, value,
                        value_text, unit, ref_min, ref_max, ref_text, flag,
                        source_quote, confidence
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        effective_doc_id,
                        record.study_date,
                        item.analyte_raw,
                        canonicalize_analyte(item.analyte_canonical or item.analyte_raw),
                        item.value,
                        item.value_text,
                        item.unit,
                        item.ref_min,
                        item.ref_max,
                        item.ref_text,
                        item.flag.value,
                        item.source_quote,
                        item.confidence,
                    ),
                )

            # Si el documento es un turno confirmado, registrarlo en la agenda automáticamente
            if (
                record.category == DocumentCategory.TURNO_O_ADMINISTRATIVO
                and record.appointment_datetime
                and record.specialty
            ):
                self._upsert_appointment_conn(
                    conn,
                    AppointmentRecord(
                        datetime_iso=record.appointment_datetime,
                        specialty=record.specialty,
                        physician=record.ordering_physician,
                        location=record.provider_name,
                        notes=record.summary,
                        linked_doc_ids=[effective_doc_id],
                    ),
                )

        return effective_doc_id, created

    def _upsert_appointment_conn(
        self, conn: sqlite3.Connection, appt: AppointmentRecord
    ) -> str:
        existing = conn.execute(
            """
            SELECT appointment_id, linked_doc_ids_json FROM appointments
            WHERE datetime_iso = ? AND specialty = ? AND COALESCE(physician, '') = COALESCE(?, '')
            """,
            (appt.datetime_iso, appt.specialty, appt.physician),
        ).fetchone()
        if existing:
            linked = list(
                dict.fromkeys(json.loads(existing["linked_doc_ids_json"]) + appt.linked_doc_ids)
            )
            conn.execute(
                """
                UPDATE appointments SET location = COALESCE(?, location),
                    notes = COALESCE(?, notes),
                    linked_doc_ids_json = ?,
                    status = ?
                WHERE appointment_id = ?
                """,
                (
                    appt.location,
                    appt.notes,
                    json.dumps(linked, ensure_ascii=False),
                    appt.status,
                    existing["appointment_id"],
                ),
            )
            return str(existing["appointment_id"])

        appt_id = appt.appointment_id or f"turno_{uuid.uuid4().hex[:8]}"
        conn.execute(
            """
            INSERT INTO appointments (
                appointment_id, datetime_iso, specialty, physician,
                location, notes, linked_doc_ids_json, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                appt_id,
                appt.datetime_iso,
                appt.specialty,
                appt.physician,
                appt.location,
                appt.notes,
                json.dumps(appt.linked_doc_ids, ensure_ascii=False),
                appt.status,
            ),
        )
        return appt_id

    def add_appointment(self, appt: AppointmentRecord) -> str:
        with self._connect() as conn:
            return self._upsert_appointment_conn(conn, appt)

    def link_document_to_appointment(self, appointment_id: str, doc_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT linked_doc_ids_json FROM appointments WHERE appointment_id = ?",
                (appointment_id,),
            ).fetchone()
            if not row:
                return False
            linked = list(dict.fromkeys(json.loads(row["linked_doc_ids_json"]) + [doc_id]))
            conn.execute(
                "UPDATE appointments SET linked_doc_ids_json = ? WHERE appointment_id = ?",
                (json.dumps(linked, ensure_ascii=False), appointment_id),
            )
            return True

    def search_documents(
        self,
        category: str | None = None,
        specialty: str | None = None,
        physician: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if category:
            clauses.append("category = ?")
            params.append(category)
        if specialty:
            clauses.append("LOWER(COALESCE(specialty, '')) LIKE ?")
            params.append(f"%{specialty.lower()}%")
        if physician:
            clauses.append("LOWER(COALESCE(ordering_physician, '')) LIKE ?")
            params.append(f"%{physician.lower()}%")
        if date_from:
            clauses.append("study_date >= ?")
            params.append(date_from)
        if date_to:
            clauses.append("study_date <= ?")
            params.append(date_to)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"""
            SELECT doc_id, filename, category, study_date, provider_name, specialty,
                   ordering_physician, study_title, summary, key_findings_json, followups_json
            FROM documents
            {where_sql}
            ORDER BY COALESCE(study_date, '') DESC, created_at DESC
            LIMIT ?
        """
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        results: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["key_findings"] = json.loads(item.pop("key_findings_json"))
            item["recommended_followups"] = json.loads(item.pop("followups_json"))
            results.append(item)
        return results

    def get_biomarker_series(self, analyte: str) -> list[dict[str, Any]]:
        canonical = canonicalize_analyte(analyte)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT l.doc_id, l.study_date, l.analyte_canonical, l.analyte_raw,
                       l.value, l.value_text, l.unit, l.ref_min, l.ref_max, l.ref_text,
                       l.flag, l.source_quote, d.provider_name, d.specialty
                FROM lab_results l
                JOIN documents d ON d.doc_id = l.doc_id
                WHERE LOWER(l.analyte_canonical) = LOWER(?)
                ORDER BY COALESCE(l.study_date, '') ASC
                """,
                (canonical,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_out_of_range(self, date_from: str | None = None) -> list[dict[str, Any]]:
        params: list[Any] = []
        date_clause = ""
        if date_from:
            date_clause = "AND l.study_date >= ?"
            params.append(date_from)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT l.doc_id, l.study_date, l.analyte_canonical, l.value, l.value_text,
                       l.unit, l.ref_text, l.flag, l.source_quote, d.provider_name, d.specialty
                FROM lab_results l
                JOIN documents d ON d.doc_id = l.doc_id
                WHERE l.flag IN ('alto', 'bajo') {date_clause}
                ORDER BY COALESCE(l.study_date, '') DESC
                """,
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def list_appointments(self, status: str | None = None) -> list[dict[str, Any]]:
        params: list[Any] = []
        where_sql = ""
        if status:
            where_sql = "WHERE status = ?"
            params.append(status)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT appointment_id, datetime_iso, specialty, physician,
                       location, notes, linked_doc_ids_json, status
                FROM appointments
                {where_sql}
                ORDER BY datetime_iso ASC
                """,
                params,
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["linked_doc_ids"] = json.loads(item.pop("linked_doc_ids_json"))
            out.append(item)
        return out

    def export_appointments_ics(self, out_path: Path) -> Path:
        """Exporta los turnos registrados a formato iCalendar (.ics) estándar."""
        appointments = self.list_appointments()
        lines = [
            "BEGIN:VCALENDAR",
            "VERSION:2.0",
            "PRODID:-//CliniTrace//IAA UBA 2026//ES",
        ]
        for appt in appointments:
            dt_start = datetime.fromisoformat(appt["datetime_iso"])
            dt_end = dt_start + timedelta(minutes=30)
            summary = f"Turno {appt['specialty']}" + (
                f" - {appt['physician']}" if appt.get("physician") else ""
            )
            lines.extend(
                [
                    "BEGIN:VEVENT",
                    f"UID:{appt['appointment_id']}@clinitrace.local",
                    f"DTSTART:{dt_start.strftime('%Y%m%dT%H%M%S')}",
                    f"DTEND:{dt_end.strftime('%Y%m%dT%H%M%S')}",
                    f"SUMMARY:{summary}",
                    f"LOCATION:{appt.get('location') or 'A confirmar'}",
                    f"DESCRIPTION:{(appt.get('notes') or '').replace(chr(10), ' ')}",
                    "END:VEVENT",
                ]
            )
        lines.append("END:VCALENDAR")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
        return out_path
