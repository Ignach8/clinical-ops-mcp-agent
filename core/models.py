"""SQLAlchemy 2.0 ORM models for the deterministic Clinical System of Record."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    TypeDecorator,
)
from sqlalchemy.engine import Dialect
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    """Return current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class UTCDateTime(TypeDecorator[datetime]):
    """Store UTC datetimes in SQLite while preserving timezone-aware UTC on load."""

    impl = DateTime
    cache_ok = True

    def process_bind_param(
        self,
        value: datetime | None,
        dialect: Dialect,
    ) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value
        return value.astimezone(UTC).replace(tzinfo=None)

    def process_result_value(
        self,
        value: datetime | None,
        dialect: Dialect,
    ) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)


class Base(DeclarativeBase):
    """Declarative base for all System of Record ORM entities."""


class Patient(Base):
    """De-identified synthetic patient record (strictly zero real PHI)."""

    __tablename__ = "patients"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    mrn_token: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    display_alias: Mapped[str] = mapped_column(String(128), nullable=False)
    age_bracket: Mapped[str] = mapped_column(String(16), nullable=False)
    primary_specialty: Mapped[str] = mapped_column(String(64), nullable=False)
    risk_tier: Mapped[str] = mapped_column(String(32), default="standard", nullable=False)
    referral_authorized_specialties_json: Mapped[str] = mapped_column(
        Text, default="[]", nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utc_now, nullable=False)

    appointments: Mapped[list[Appointment]] = relationship(
        back_populates="patient", cascade="all, delete-orphan"
    )
    pending_approvals: Mapped[list[PendingApproval]] = relationship(back_populates="patient")


class Clinician(Base):
    """Clinician roster and deterministic scheduling constraints."""

    __tablename__ = "clinicians"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    display_name: Mapped[str] = mapped_column(String(128), nullable=False)
    specialty: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    clinic_location: Mapped[str] = mapped_column(String(128), nullable=False)
    work_days_json: Mapped[str] = mapped_column(String(64), default="[0,1,2,3,4]", nullable=False)
    work_start_hour: Mapped[int] = mapped_column(Integer, default=8, nullable=False)
    work_end_hour: Mapped[int] = mapped_column(Integer, default=17, nullable=False)
    slot_duration_minutes: Mapped[int] = mapped_column(Integer, default=30, nullable=False)
    accepting_referrals: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    appointments: Mapped[list[Appointment]] = relationship(
        back_populates="clinician", cascade="all, delete-orphan"
    )
    pending_approvals: Mapped[list[PendingApproval]] = relationship(back_populates="clinician")


class Appointment(Base):
    """Authoritative committed clinical schedule entry."""

    __tablename__ = "appointments"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    patient_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("patients.id"), index=True, nullable=False
    )
    clinician_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("clinicians.id"), index=True, nullable=False
    )
    specialty: Mapped[str] = mapped_column(String(64), nullable=False)
    visit_type: Mapped[str] = mapped_column(String(32), nullable=False)
    start_time: Mapped[datetime] = mapped_column(UTCDateTime, index=True, nullable=False)
    end_time: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="scheduled", index=True, nullable=False)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=utc_now, onupdate=utc_now, nullable=False
    )

    patient: Mapped[Patient] = relationship(back_populates="appointments")
    clinician: Mapped[Clinician] = relationship(back_populates="appointments")


class PendingApproval(Base):
    """Human-in-the-Loop (HITL) staged write proposal awaiting explicit operator decision."""

    __tablename__ = "pending_approvals"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    trace_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    action_type: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(
        String(32), default="PENDING_APPROVAL", index=True, nullable=False
    )
    patient_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("patients.id"), index=True, nullable=False
    )
    clinician_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("clinicians.id"), index=True, nullable=False
    )
    target_appointment_id: Mapped[str | None] = mapped_column(
        String(32), ForeignKey("appointments.id"), nullable=True
    )
    proposed_start_time: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False)
    proposed_end_time: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False)
    specialty: Mapped[str] = mapped_column(String(64), nullable=False)
    visit_type: Mapped[str] = mapped_column(String(32), nullable=False)
    rationale: Mapped[str] = mapped_column(Text, nullable=False)
    validation_snapshot_json: Mapped[str] = mapped_column(Text, nullable=False)
    requested_by: Mapped[str] = mapped_column(
        String(64), default="clinical-ops-agent", nullable=False
    )
    reviewed_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    reviewer_comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    committed_appointment_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utc_now, nullable=False)
    reviewed_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)

    patient: Mapped[Patient] = relationship(back_populates="pending_approvals")
    clinician: Mapped[Clinician] = relationship(back_populates="pending_approvals")


class AuditLog(Base):
    """Immutable append-only regulatory audit trail of all agent and operator actions."""

    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trace_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    event_type: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    actor: Mapped[str] = mapped_column(String(64), nullable=False)
    entity_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    entity_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    outcome_status: Mapped[str] = mapped_column(String(32), nullable=False)
    details_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utc_now, nullable=False)


class RequestTelemetry(Base):
    """Persisted Day-2 observability metrics per processed operational request."""

    __tablename__ = "request_telemetry"

    trace_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    tool_calls_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    steps_taken: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    estimated_cost_usd: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    outcome_status: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    approval_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utc_now, nullable=False)
