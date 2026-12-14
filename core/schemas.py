"""Pydantic v2 domain, MCP tool, approval, and observability schemas."""

from __future__ import annotations

from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ActionType(StrEnum):
    """Supported clinical schedule mutation proposals."""

    SCHEDULE = "schedule"
    RESCHEDULE = "reschedule"
    REFERRAL_BOOKING = "referral_booking"
    CANCEL = "cancel"


class VisitType(StrEnum):
    """Clinical visit classification governing protocol rules."""

    FOLLOW_UP = "follow_up"
    INITIAL_CONSULT = "initial_consult"
    REFERRAL_CONSULT = "referral_consult"
    URGENT_REVIEW = "urgent_review"


class AppointmentStatus(StrEnum):
    """Lifecycle states of a committed appointment."""

    SCHEDULED = "scheduled"
    RESCHEDULED = "rescheduled"
    CANCELLED = "cancelled"
    COMPLETED = "completed"


class ApprovalStatus(StrEnum):
    """Lifecycle states of a HITL approval record."""

    PENDING_APPROVAL = "PENDING_APPROVAL"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    CONFLICT_ON_COMMIT = "CONFLICT_ON_COMMIT"


class OutcomeStatus(StrEnum):
    """Terminal outcomes for an agent orchestration request."""

    COMPLETED_READ_ONLY = "COMPLETED_READ_ONLY"
    PENDING_HUMAN_APPROVAL = "PENDING_HUMAN_APPROVAL"
    VALIDATION_REJECTED = "VALIDATION_REJECTED"
    CIRCUIT_BREAKER_TRIPPED = "CIRCUIT_BREAKER_TRIPPED"
    ERROR = "ERROR"


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


class AppointmentSummary(BaseModel):
    """Read-only view of a committed appointment."""

    model_config = ConfigDict(from_attributes=True)

    appointment_id: str
    patient_id: str
    patient_alias: str
    clinician_id: str
    clinician_name: str
    specialty: str
    visit_type: str
    start_time: datetime
    end_time: datetime
    status: str
    notes: str | None = None


class SearchPatientAppointmentsInput(BaseModel):
    """Typed input for read-only MCP tool `search_patient_appointments`."""

    patient_id: str = Field(..., min_length=3, max_length=32, description="Synthetic patient ID.")
    include_inactive: bool = Field(
        default=False,
        description="Whether to include cancelled or completed appointments.",
    )


class SearchPatientAppointmentsOutput(BaseModel):
    """Typed output for read-only MCP tool `search_patient_appointments`."""

    patient_id: str
    patient_exists: bool
    patient_alias: str | None = None
    primary_specialty: str | None = None
    risk_tier: str | None = None
    referral_authorized_specialties: list[str] = Field(default_factory=list)
    appointments: list[AppointmentSummary] = Field(default_factory=list)


class AvailableSlot(BaseModel):
    """Open bookable time window for a clinician."""

    clinician_id: str
    clinician_name: str
    specialty: str
    clinic_location: str
    start_time: datetime
    end_time: datetime


class CheckClinicianAvailabilityInput(BaseModel):
    """Typed input for read-only MCP tool `check_clinician_availability`."""

    specialty: str = Field(..., min_length=2, max_length=64, description="Clinical specialty name.")
    target_date: date = Field(..., description="Target ISO date (YYYY-MM-DD) in UTC.")
    clinician_id: str | None = Field(
        default=None,
        description="Optional specific clinician ID to filter availability.",
    )
    duration_minutes: int = Field(
        default=30,
        ge=15,
        le=120,
        description="Desired appointment slot length in minutes.",
    )


class CheckClinicianAvailabilityOutput(BaseModel):
    """Typed output for read-only MCP tool `check_clinician_availability`."""

    specialty: str
    target_date: date
    clinicians_checked: int
    available_slots: list[AvailableSlot] = Field(default_factory=list)


class ProtocolConstraints(BaseModel):
    """Deterministic clinical protocol rule specification for a specialty."""

    specialty: str
    requires_referral_for_new_visit: bool
    allowed_durations_minutes: list[int]
    min_lead_time_hours: int
    urgent_min_lead_time_hours: int
    max_advance_days: int
    hitl_approval_required: bool = True
    notes: str


class GetProtocolConstraintsInput(BaseModel):
    """Typed input for read-only MCP tool `get_protocol_constraints`."""

    specialty: str = Field(..., min_length=2, max_length=64, description="Clinical specialty name.")
    visit_type: VisitType | None = Field(
        default=None,
        description="Optional visit type for context-specific guidance.",
    )


class GetProtocolConstraintsOutput(BaseModel):
    """Typed output for read-only MCP tool `get_protocol_constraints`."""

    found: bool
    constraints: ProtocolConstraints | None = None
    available_specialties: list[str] = Field(default_factory=list)


class ValidationViolation(BaseModel):
    """Structured deterministic rule failure or advisory warning."""

    rule_code: str
    message: str
    severity: Literal["error", "warning"] = "error"


class ValidationResult(BaseModel):
    """Outcome of running the deterministic clinical rule engine."""

    is_valid: bool
    checked_rules: list[str] = Field(default_factory=list)
    violations: list[ValidationViolation] = Field(default_factory=list)
    warnings: list[ValidationViolation] = Field(default_factory=list)


class ProposeScheduleChangeInput(BaseModel):
    """Typed input for write-proposal MCP tool `propose_schedule_change`."""

    action_type: ActionType = Field(
        ...,
        description="Requested action: schedule, reschedule, referral_booking, or cancel.",
    )
    patient_id: str = Field(..., min_length=3, max_length=32)
    clinician_id: str = Field(..., min_length=3, max_length=32)
    specialty: str = Field(..., min_length=2, max_length=64)
    visit_type: VisitType = Field(default=VisitType.FOLLOW_UP)
    proposed_start_time: datetime = Field(..., description="ISO-8601 UTC start timestamp.")
    proposed_end_time: datetime = Field(..., description="ISO-8601 UTC end timestamp.")
    target_appointment_id: str | None = Field(
        default=None,
        description="Existing appointment ID required for reschedule or cancel actions.",
    )
    rationale: str = Field(
        ...,
        min_length=5,
        max_length=1000,
        description="Operational rationale explaining why this schedule change is proposed.",
    )
    trace_id: str = Field(
        default="untracked",
        max_length=64,
        description="Request correlation trace ID for audit linkage.",
    )

    @field_validator("proposed_start_time", "proposed_end_time")
    @classmethod
    def normalize_utc(cls, value: datetime) -> datetime:
        return _ensure_utc(value)


class ProposeScheduleChangeOutput(BaseModel):
    """Typed output for `propose_schedule_change`. Never mutates appointments directly."""

    accepted: bool
    status: Literal["PENDING_APPROVAL", "VALIDATION_REJECTED"]
    approval_id: str | None = None
    requires_human_approval: bool = True
    message: str
    validation: ValidationResult


class PendingApprovalView(BaseModel):
    """Operator-facing view of a staged HITL write proposal."""

    approval_id: str
    trace_id: str
    action_type: str
    status: str
    patient_id: str
    patient_alias: str
    clinician_id: str
    clinician_name: str
    target_appointment_id: str | None = None
    proposed_start_time: datetime
    proposed_end_time: datetime
    specialty: str
    visit_type: str
    rationale: str
    requested_by: str
    reviewed_by: str | None = None
    reviewer_comment: str | None = None
    committed_appointment_id: str | None = None
    validation_snapshot: ValidationResult
    created_at: datetime
    reviewed_at: datetime | None = None


class ApprovalDecisionInput(BaseModel):
    """Human reviewer decision payload for approve/reject API endpoints."""

    reviewer_id: str = Field(
        default="ops-coordinator-01",
        min_length=2,
        max_length=64,
        description="Authenticated human operator identifier.",
    )
    comment: str | None = Field(
        default=None,
        max_length=500,
        description="Optional clinical/operational justification note.",
    )


class ApprovalDecisionOutput(BaseModel):
    """Response returned after a human operator approves or rejects a proposal."""

    approval_id: str
    status: ApprovalStatus
    committed_appointment_id: str | None = None
    reviewed_by: str
    reviewed_at: datetime
    message: str
    validation: ValidationResult | None = None


class RequestTelemetryRecord(BaseModel):
    """Structured per-request Day-2 observability payload."""

    timestamp: datetime
    trace_id: str
    model_name: str
    tool_calls_count: int
    steps_taken: int
    latency_ms: float
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    outcome_status: OutcomeStatus
    approval_id: str | None = None


class MetricsSummaryResponse(BaseModel):
    """Aggregated Day-2 observability metrics exposed via GET /metrics/summary."""

    total_requests: int
    total_tool_calls: int
    avg_tool_calls_per_request: float
    avg_latency_ms: float
    p95_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    total_estimated_cost_usd: float
    estimated_cost_per_1000_requests_usd: float
    outcome_counts: dict[str, int]
    approvals_summary: dict[str, int]
