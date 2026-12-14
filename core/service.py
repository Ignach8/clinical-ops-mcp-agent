"""Transactional System-of-Record service layer for clinical operations.

Encapsulates all read queries, HITL proposal creation, and human-authorized
state commits with full audit trail emission and TOCTOU re-validation.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, time, timedelta

from sqlalchemy import and_, select
from sqlalchemy.orm import Session

from core.models import Appointment, AuditLog, Clinician, Patient, PendingApproval, utc_now
from core.schemas import (
    ActionType,
    AppointmentStatus,
    AppointmentSummary,
    ApprovalDecisionInput,
    ApprovalDecisionOutput,
    ApprovalStatus,
    AvailableSlot,
    CheckClinicianAvailabilityInput,
    CheckClinicianAvailabilityOutput,
    GetProtocolConstraintsInput,
    GetProtocolConstraintsOutput,
    PendingApprovalView,
    ProposeScheduleChangeInput,
    ProposeScheduleChangeOutput,
    SearchPatientAppointmentsInput,
    SearchPatientAppointmentsOutput,
    ValidationResult,
    VisitType,
)
from core.validators import (
    ACTIVE_APPOINTMENT_STATUSES,
    PROTOCOL_REGISTRY,
    get_protocol_for_specialty,
    parse_json_int_list,
    parse_json_str_list,
    validate_schedule_proposal,
)


class ApprovalNotFoundError(LookupError):
    """Raised when a requested pending approval ID does not exist."""


class ApprovalStateError(ValueError):
    """Raised when an approval has already been finalized."""


def record_audit_event(
    session: Session,
    *,
    trace_id: str,
    event_type: str,
    actor: str,
    outcome_status: str,
    entity_type: str | None = None,
    entity_id: str | None = None,
    details: dict[str, object] | None = None,
) -> AuditLog:
    """Append an immutable audit log record within the current transaction."""
    entry = AuditLog(
        trace_id=trace_id,
        event_type=event_type,
        actor=actor,
        entity_type=entity_type,
        entity_id=entity_id,
        outcome_status=outcome_status,
        details_json=json.dumps(details or {}, default=str),
    )
    session.add(entry)
    session.flush()
    return entry


def search_patient_appointments(
    session: Session,
    params: SearchPatientAppointmentsInput,
) -> SearchPatientAppointmentsOutput:
    """Read-only lookup of a patient's profile and scheduled appointments."""
    patient = session.get(Patient, params.patient_id)
    if patient is None:
        return SearchPatientAppointmentsOutput(
            patient_id=params.patient_id,
            patient_exists=False,
        )

    stmt = (
        select(Appointment, Clinician)
        .join(Clinician, Appointment.clinician_id == Clinician.id)
        .where(Appointment.patient_id == patient.id)
        .order_by(Appointment.start_time.asc())
    )
    if not params.include_inactive:
        stmt = stmt.where(Appointment.status.in_(ACTIVE_APPOINTMENT_STATUSES))

    rows = session.execute(stmt).all()
    summaries = [
        AppointmentSummary(
            appointment_id=appt.id,
            patient_id=patient.id,
            patient_alias=patient.display_alias,
            clinician_id=clinician.id,
            clinician_name=clinician.display_name,
            specialty=appt.specialty,
            visit_type=appt.visit_type,
            start_time=appt.start_time,
            end_time=appt.end_time,
            status=appt.status,
            notes=appt.notes,
        )
        for appt, clinician in rows
    ]

    return SearchPatientAppointmentsOutput(
        patient_id=patient.id,
        patient_exists=True,
        patient_alias=patient.display_alias,
        primary_specialty=patient.primary_specialty,
        risk_tier=patient.risk_tier,
        referral_authorized_specialties=parse_json_str_list(
            patient.referral_authorized_specialties_json
        ),
        appointments=summaries,
    )


def check_clinician_availability(
    session: Session,
    params: CheckClinicianAvailabilityInput,
    *,
    reference_now: datetime | None = None,
) -> CheckClinicianAvailabilityOutput:
    """Compute open bookable slots for active clinicians matching specialty and date."""
    now = reference_now or datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)

    normalized_specialty = params.specialty.strip().lower()
    stmt = select(Clinician).where(
        and_(
            Clinician.active.is_(True),
            Clinician.specialty == normalized_specialty,
        )
    )
    if params.clinician_id:
        stmt = stmt.where(Clinician.id == params.clinician_id)

    clinicians = list(session.scalars(stmt.order_by(Clinician.id.asc())).all())
    available_slots: list[AvailableSlot] = []
    day_start = datetime.combine(params.target_date, time(0, 0), tzinfo=UTC)
    day_end = day_start + timedelta(days=1)

    for clinician in clinicians:
        work_days = parse_json_int_list(clinician.work_days_json)
        if params.target_date.weekday() not in work_days:
            continue

        existing_appts = list(
            session.scalars(
                select(Appointment)
                .where(
                    and_(
                        Appointment.clinician_id == clinician.id,
                        Appointment.status.in_(ACTIVE_APPOINTMENT_STATUSES),
                        Appointment.start_time < day_end,
                        Appointment.end_time > day_start,
                    )
                )
                .order_by(Appointment.start_time.asc())
            ).all()
        )

        cursor = datetime.combine(
            params.target_date, time(clinician.work_start_hour, 0), tzinfo=UTC
        )
        work_end = datetime.combine(
            params.target_date, time(clinician.work_end_hour, 0), tzinfo=UTC
        )
        step = timedelta(minutes=params.duration_minutes)

        while cursor + step <= work_end:
            slot_end = cursor + step
            if cursor >= now:
                overlaps = any(
                    appt.start_time < slot_end and appt.end_time > cursor
                    for appt in existing_appts
                )
                if not overlaps:
                    available_slots.append(
                        AvailableSlot(
                            clinician_id=clinician.id,
                            clinician_name=clinician.display_name,
                            specialty=clinician.specialty,
                            clinic_location=clinician.clinic_location,
                            start_time=cursor,
                            end_time=slot_end,
                        )
                    )
            cursor = slot_end

    return CheckClinicianAvailabilityOutput(
        specialty=normalized_specialty,
        target_date=params.target_date,
        clinicians_checked=len(clinicians),
        available_slots=available_slots,
    )


def get_protocol_constraints(
    params: GetProtocolConstraintsInput,
) -> GetProtocolConstraintsOutput:
    """Return deterministic clinical protocol constraints for a specialty."""
    constraints = get_protocol_for_specialty(params.specialty)
    return GetProtocolConstraintsOutput(
        found=constraints is not None,
        constraints=constraints,
        available_specialties=sorted(PROTOCOL_REGISTRY.keys()),
    )


def propose_schedule_change(
    session: Session,
    proposal: ProposeScheduleChangeInput,
    *,
    reference_now: datetime | None = None,
    requested_by: str = "clinical-ops-agent",
) -> ProposeScheduleChangeOutput:
    """Validate deterministic rules and stage a PENDING_APPROVAL record.

    NEVER writes directly to the `appointments` table.
    """
    validation = validate_schedule_proposal(session, proposal, reference_now=reference_now)

    if not validation.is_valid:
        record_audit_event(
            session,
            trace_id=proposal.trace_id,
            event_type="PROPOSAL_VALIDATION_FAILED",
            actor=requested_by,
            entity_type="patient",
            entity_id=proposal.patient_id,
            outcome_status="VALIDATION_REJECTED",
            details={
                "action_type": proposal.action_type.value,
                "clinician_id": proposal.clinician_id,
                "violations": [v.model_dump() for v in validation.violations],
            },
        )
        violation_summary = "; ".join(
            f"[{v.rule_code}] {v.message}" for v in validation.violations
        )
        return ProposeScheduleChangeOutput(
            accepted=False,
            status="VALIDATION_REJECTED",
            approval_id=None,
            requires_human_approval=True,
            message=f"Deterministic validation failed: {violation_summary}",
            validation=validation,
        )

    approval_id = f"APR-{uuid.uuid4().hex[:10].upper()}"
    pending = PendingApproval(
        id=approval_id,
        trace_id=proposal.trace_id,
        action_type=proposal.action_type.value,
        status=ApprovalStatus.PENDING_APPROVAL.value,
        patient_id=proposal.patient_id,
        clinician_id=proposal.clinician_id,
        target_appointment_id=proposal.target_appointment_id,
        proposed_start_time=proposal.proposed_start_time,
        proposed_end_time=proposal.proposed_end_time,
        specialty=proposal.specialty.strip().lower(),
        visit_type=proposal.visit_type.value,
        rationale=proposal.rationale,
        validation_snapshot_json=validation.model_dump_json(),
        requested_by=requested_by,
    )
    session.add(pending)
    session.flush()

    record_audit_event(
        session,
        trace_id=proposal.trace_id,
        event_type="PROPOSAL_CREATED",
        actor=requested_by,
        entity_type="pending_approval",
        entity_id=approval_id,
        outcome_status=ApprovalStatus.PENDING_APPROVAL.value,
        details={
            "action_type": proposal.action_type.value,
            "patient_id": proposal.patient_id,
            "clinician_id": proposal.clinician_id,
            "proposed_start_time": proposal.proposed_start_time.isoformat(),
            "proposed_end_time": proposal.proposed_end_time.isoformat(),
            "warnings": [w.model_dump() for w in validation.warnings],
        },
    )

    return ProposeScheduleChangeOutput(
        accepted=True,
        status="PENDING_APPROVAL",
        approval_id=approval_id,
        requires_human_approval=True,
        message=(
            f"Proposal '{approval_id}' passed deterministic validation and is staged for "
            f"human review. No appointment has been modified yet."
        ),
        validation=validation,
    )


def _to_pending_approval_view(
    approval: PendingApproval,
    patient: Patient,
    clinician: Clinician,
) -> PendingApprovalView:
    snapshot = ValidationResult.model_validate_json(approval.validation_snapshot_json)
    return PendingApprovalView(
        approval_id=approval.id,
        trace_id=approval.trace_id,
        action_type=approval.action_type,
        status=approval.status,
        patient_id=approval.patient_id,
        patient_alias=patient.display_alias,
        clinician_id=approval.clinician_id,
        clinician_name=clinician.display_name,
        target_appointment_id=approval.target_appointment_id,
        proposed_start_time=approval.proposed_start_time,
        proposed_end_time=approval.proposed_end_time,
        specialty=approval.specialty,
        visit_type=approval.visit_type,
        rationale=approval.rationale,
        requested_by=approval.requested_by,
        reviewed_by=approval.reviewed_by,
        reviewer_comment=approval.reviewer_comment,
        committed_appointment_id=approval.committed_appointment_id,
        validation_snapshot=snapshot,
        created_at=approval.created_at,
        reviewed_at=approval.reviewed_at,
    )


def list_pending_approvals(
    session: Session,
    *,
    status_filter: ApprovalStatus | None = ApprovalStatus.PENDING_APPROVAL,
) -> list[PendingApprovalView]:
    """List staged HITL proposals joined with patient and clinician display context."""
    stmt = (
        select(PendingApproval, Patient, Clinician)
        .join(Patient, PendingApproval.patient_id == Patient.id)
        .join(Clinician, PendingApproval.clinician_id == Clinician.id)
        .order_by(PendingApproval.created_at.desc())
    )
    if status_filter is not None:
        stmt = stmt.where(PendingApproval.status == status_filter.value)

    rows = session.execute(stmt).all()
    return [
        _to_pending_approval_view(approval, patient, clinician)
        for approval, patient, clinician in rows
    ]


def approve_proposal(
    session: Session,
    approval_id: str,
    decision: ApprovalDecisionInput,
    *,
    reference_now: datetime | None = None,
) -> ApprovalDecisionOutput:
    """Human-authorized commit of a staged proposal with atomic TOCTOU re-validation."""
    approval = session.get(PendingApproval, approval_id)
    if approval is None:
        raise ApprovalNotFoundError(f"Approval '{approval_id}' was not found.")
    if approval.status != ApprovalStatus.PENDING_APPROVAL.value:
        raise ApprovalStateError(
            f"Approval '{approval_id}' is already finalized with status '{approval.status}'."
        )

    # Re-run deterministic validator immediately before mutating System of Record
    recheck_input = ProposeScheduleChangeInput(
        action_type=ActionType(approval.action_type),
        patient_id=approval.patient_id,
        clinician_id=approval.clinician_id,
        specialty=approval.specialty,
        visit_type=VisitType(approval.visit_type),
        proposed_start_time=approval.proposed_start_time,
        proposed_end_time=approval.proposed_end_time,
        target_appointment_id=approval.target_appointment_id,
        rationale=approval.rationale,
        trace_id=approval.trace_id,
    )
    revalidation = validate_schedule_proposal(
        session,
        recheck_input,
        reference_now=reference_now,
        exclude_approval_id=approval.id,
    )
    reviewed_at = utc_now()

    if not revalidation.is_valid:
        approval.status = ApprovalStatus.CONFLICT_ON_COMMIT.value
        approval.reviewed_by = decision.reviewer_id
        approval.reviewer_comment = (
            decision.comment or "Automatically blocked during commit due to state conflict."
        )
        approval.reviewed_at = reviewed_at
        session.flush()

        record_audit_event(
            session,
            trace_id=approval.trace_id,
            event_type="APPROVAL_CONFLICT",
            actor=decision.reviewer_id,
            entity_type="pending_approval",
            entity_id=approval.id,
            outcome_status=ApprovalStatus.CONFLICT_ON_COMMIT.value,
            details={"violations": [v.model_dump() for v in revalidation.violations]},
        )
        summary = "; ".join(f"[{v.rule_code}] {v.message}" for v in revalidation.violations)
        return ApprovalDecisionOutput(
            approval_id=approval.id,
            status=ApprovalStatus.CONFLICT_ON_COMMIT,
            committed_appointment_id=None,
            reviewed_by=decision.reviewer_id,
            reviewed_at=reviewed_at,
            message=(
                f"Cannot commit approval '{approval.id}' due to deterministic conflict: "
                f"{summary}"
            ),
            validation=revalidation,
        )

    action = ActionType(approval.action_type)
    committed_id: str

    if action in (ActionType.SCHEDULE, ActionType.REFERRAL_BOOKING):
        committed_id = f"APT-{uuid.uuid4().hex[:8].upper()}"
        new_appt = Appointment(
            id=committed_id,
            patient_id=approval.patient_id,
            clinician_id=approval.clinician_id,
            specialty=approval.specialty,
            visit_type=approval.visit_type,
            start_time=approval.proposed_start_time,
            end_time=approval.proposed_end_time,
            status=AppointmentStatus.SCHEDULED.value,
            notes=f"Committed via HITL approval {approval.id}. {approval.rationale}",
        )
        session.add(new_appt)
    elif action == ActionType.RESCHEDULE:
        assert approval.target_appointment_id is not None
        target = session.get(Appointment, approval.target_appointment_id)
        assert target is not None
        target.clinician_id = approval.clinician_id
        target.specialty = approval.specialty
        target.visit_type = approval.visit_type
        target.start_time = approval.proposed_start_time
        target.end_time = approval.proposed_end_time
        target.status = AppointmentStatus.RESCHEDULED.value
        target.notes = f"Rescheduled via HITL approval {approval.id}. {approval.rationale}"
        target.updated_at = reviewed_at
        committed_id = target.id
    else:  # ActionType.CANCEL
        assert approval.target_appointment_id is not None
        target = session.get(Appointment, approval.target_appointment_id)
        assert target is not None
        target.status = AppointmentStatus.CANCELLED.value
        target.notes = f"Cancelled via HITL approval {approval.id}. {approval.rationale}"
        target.updated_at = reviewed_at
        committed_id = target.id

    approval.status = ApprovalStatus.APPROVED.value
    approval.reviewed_by = decision.reviewer_id
    approval.reviewer_comment = decision.comment
    approval.reviewed_at = reviewed_at
    approval.committed_appointment_id = committed_id
    session.flush()

    record_audit_event(
        session,
        trace_id=approval.trace_id,
        event_type="APPROVAL_COMMITTED",
        actor=decision.reviewer_id,
        entity_type="appointment",
        entity_id=committed_id,
        outcome_status=ApprovalStatus.APPROVED.value,
        details={
            "approval_id": approval.id,
            "action_type": approval.action_type,
            "comment": decision.comment,
        },
    )

    return ApprovalDecisionOutput(
        approval_id=approval.id,
        status=ApprovalStatus.APPROVED,
        committed_appointment_id=committed_id,
        reviewed_by=decision.reviewer_id,
        reviewed_at=reviewed_at,
        message=(
            f"Approval '{approval.id}' committed cleanly to appointment '{committed_id}'."
        ),
        validation=revalidation,
    )


def reject_proposal(
    session: Session,
    approval_id: str,
    decision: ApprovalDecisionInput,
) -> ApprovalDecisionOutput:
    """Human-authorized rejection of a staged proposal with zero appointment mutation."""
    approval = session.get(PendingApproval, approval_id)
    if approval is None:
        raise ApprovalNotFoundError(f"Approval '{approval_id}' was not found.")
    if approval.status != ApprovalStatus.PENDING_APPROVAL.value:
        raise ApprovalStateError(
            f"Approval '{approval_id}' is already finalized with status '{approval.status}'."
        )

    reviewed_at = utc_now()
    approval.status = ApprovalStatus.REJECTED.value
    approval.reviewed_by = decision.reviewer_id
    approval.reviewer_comment = decision.comment
    approval.reviewed_at = reviewed_at
    session.flush()

    record_audit_event(
        session,
        trace_id=approval.trace_id,
        event_type="APPROVAL_REJECTED",
        actor=decision.reviewer_id,
        entity_type="pending_approval",
        entity_id=approval.id,
        outcome_status=ApprovalStatus.REJECTED.value,
        details={"comment": decision.comment},
    )

    return ApprovalDecisionOutput(
        approval_id=approval.id,
        status=ApprovalStatus.REJECTED,
        committed_appointment_id=None,
        reviewed_by=decision.reviewer_id,
        reviewed_at=reviewed_at,
        message=(
            f"Approval '{approval.id}' rejected by '{decision.reviewer_id}'. "
            "No changes applied."
        ),
    )
