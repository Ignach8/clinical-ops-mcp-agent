"""Pure deterministic clinical scheduling and protocol validation rules.

This module is strictly non-LLM and enforces hard clinical operations invariants
both when proposing a schedule change and again immediately prior to HITL commit
(eliminating Time-of-Check to Time-of-Use race conditions).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

from sqlalchemy import and_, select
from sqlalchemy.orm import Session

from core.models import Appointment, Clinician, Patient, PendingApproval
from core.schemas import (
    ActionType,
    AppointmentStatus,
    ApprovalStatus,
    ProposeScheduleChangeInput,
    ProtocolConstraints,
    ValidationResult,
    ValidationViolation,
    VisitType,
)

ACTIVE_APPOINTMENT_STATUSES: tuple[str, ...] = (
    AppointmentStatus.SCHEDULED.value,
    AppointmentStatus.RESCHEDULED.value,
)

PROTOCOL_REGISTRY: dict[str, ProtocolConstraints] = {
    "cardiology": ProtocolConstraints(
        specialty="cardiology",
        requires_referral_for_new_visit=True,
        allowed_durations_minutes=[30, 45, 60],
        min_lead_time_hours=2,
        urgent_min_lead_time_hours=0,
        max_advance_days=90,
        hitl_approval_required=True,
        notes=(
            "Initial and referral cardiology consultations require an active specialty "
            "referral authorization. All schedule mutations require human sign-off."
        ),
    ),
    "neurology": ProtocolConstraints(
        specialty="neurology",
        requires_referral_for_new_visit=True,
        allowed_durations_minutes=[45, 60],
        min_lead_time_hours=4,
        urgent_min_lead_time_hours=1,
        max_advance_days=90,
        hitl_approval_required=True,
        notes=(
            "Neurology consults require 45 or 60 minute slots and prior specialty "
            "referral authorization for new patients."
        ),
    ),
    "oncology": ProtocolConstraints(
        specialty="oncology",
        requires_referral_for_new_visit=True,
        allowed_durations_minutes=[45, 60],
        min_lead_time_hours=2,
        urgent_min_lead_time_hours=0,
        max_advance_days=60,
        hitl_approval_required=True,
        notes=(
            "Oncology consultations require referral authorization and strict "
            "clinician specialty alignment; urgent reviews may bypass standard lead time."
        ),
    ),
    "orthopedics": ProtocolConstraints(
        specialty="orthopedics",
        requires_referral_for_new_visit=True,
        allowed_durations_minutes=[30, 45],
        min_lead_time_hours=2,
        urgent_min_lead_time_hours=1,
        max_advance_days=90,
        hitl_approval_required=True,
        notes="Orthopedic consults require 30 or 45 minute slots and referral verification.",
    ),
    "primary_care": ProtocolConstraints(
        specialty="primary_care",
        requires_referral_for_new_visit=False,
        allowed_durations_minutes=[15, 30, 45],
        min_lead_time_hours=1,
        urgent_min_lead_time_hours=0,
        max_advance_days=120,
        hitl_approval_required=True,
        notes="Primary care visits do not require prior referral authorization.",
    ),
}


def get_protocol_for_specialty(specialty: str) -> ProtocolConstraints | None:
    """Return deterministic protocol constraints for a normalized specialty key."""
    return PROTOCOL_REGISTRY.get(specialty.strip().lower())


def parse_json_str_list(raw: str) -> list[str]:
    """Safely deserialize a JSON string list stored in SQLite."""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if isinstance(parsed, list):
        return [str(item).strip().lower() for item in parsed]
    return []


def parse_json_int_list(raw: str) -> list[int]:
    """Safely deserialize a JSON integer list stored in SQLite."""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if isinstance(parsed, list):
        result: list[int] = []
        for item in parsed:
            if isinstance(item, int):
                result.append(item)
        return result
    return []


def validate_schedule_proposal(
    session: Session,
    proposal: ProposeScheduleChangeInput,
    *,
    reference_now: datetime | None = None,
    exclude_approval_id: str | None = None,
) -> ValidationResult:
    """Run all deterministic scheduling, specialty, referral, and conflict checks."""
    now = reference_now or datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)

    checked_rules: list[str] = []
    violations: list[ValidationViolation] = []
    warnings: list[ValidationViolation] = []

    normalized_specialty = proposal.specialty.strip().lower()

    # 1. Patient existence
    checked_rules.append("PATIENT_EXISTS")
    patient = session.get(Patient, proposal.patient_id)
    if patient is None:
        violations.append(
            ValidationViolation(
                rule_code="PATIENT_EXISTS",
                message=f"Patient '{proposal.patient_id}' does not exist in System of Record.",
            )
        )

    # 2. Clinician existence & active flag
    checked_rules.append("CLINICIAN_ACTIVE")
    clinician = session.get(Clinician, proposal.clinician_id)
    if clinician is None:
        violations.append(
            ValidationViolation(
                rule_code="CLINICIAN_ACTIVE",
                message=f"Clinician '{proposal.clinician_id}' does not exist in System of Record.",
            )
        )
    elif not clinician.active:
        violations.append(
            ValidationViolation(
                rule_code="CLINICIAN_ACTIVE",
                message=f"Clinician '{clinician.id}' ({clinician.display_name}) is inactive.",
            )
        )

    # 3. Specialty protocol registry
    checked_rules.append("PROTOCOL_SPECIALTY_KNOWN")
    protocol = get_protocol_for_specialty(normalized_specialty)
    if protocol is None:
        violations.append(
            ValidationViolation(
                rule_code="PROTOCOL_SPECIALTY_KNOWN",
                message=(
                    f"Specialty '{proposal.specialty}' is not defined in clinical protocol "
                    f"registry. Allowed: {sorted(PROTOCOL_REGISTRY.keys())}."
                ),
            )
        )

    # 4. Specialty alignment with clinician
    if clinician is not None:
        checked_rules.append("SPECIALTY_MATCH")
        if clinician.specialty.strip().lower() != normalized_specialty:
            violations.append(
                ValidationViolation(
                    rule_code="SPECIALTY_MATCH",
                    message=(
                        f"Specialty mismatch: clinician '{clinician.id}' practices "
                        f"'{clinician.specialty}', cannot fulfill '{normalized_specialty}'."
                    ),
                )
            )

    # 5. Target appointment validation for reschedule / cancel
    if proposal.action_type in (ActionType.RESCHEDULE, ActionType.CANCEL):
        checked_rules.append("TARGET_APPOINTMENT_VALID")
        if not proposal.target_appointment_id:
            violations.append(
                ValidationViolation(
                    rule_code="TARGET_APPOINTMENT_VALID",
                    message=(
                        f"Action '{proposal.action_type.value}' requires "
                        "'target_appointment_id'."
                    ),
                )
            )
        else:
            target = session.get(Appointment, proposal.target_appointment_id)
            if target is None:
                violations.append(
                    ValidationViolation(
                        rule_code="TARGET_APPOINTMENT_VALID",
                        message=(
                            f"Target appointment '{proposal.target_appointment_id}' not found."
                        ),
                    )
                )
            elif target.patient_id != proposal.patient_id:
                violations.append(
                    ValidationViolation(
                        rule_code="TARGET_APPOINTMENT_VALID",
                        message=(
                            f"Target appointment '{target.id}' does not belong to patient "
                            f"'{proposal.patient_id}'."
                        ),
                    )
                )
            elif target.status not in ACTIVE_APPOINTMENT_STATUSES:
                violations.append(
                    ValidationViolation(
                        rule_code="TARGET_APPOINTMENT_VALID",
                        message=(
                            f"Target appointment '{target.id}' is in terminal status "
                            f"'{target.status}' and cannot be modified."
                        ),
                    )
                )

    # Cancellations release capacity rather than claiming a slot
    if proposal.action_type == ActionType.CANCEL:
        return ValidationResult(
            is_valid=len(violations) == 0,
            checked_rules=checked_rules,
            violations=violations,
            warnings=warnings,
        )

    # 6. Time range & protocol duration check
    checked_rules.append("VALID_TIME_RANGE")
    start_dt = proposal.proposed_start_time
    end_dt = proposal.proposed_end_time
    duration_minutes = int((end_dt - start_dt).total_seconds() // 60)
    if end_dt <= start_dt:
        violations.append(
            ValidationViolation(
                rule_code="VALID_TIME_RANGE",
                message="proposed_end_time must be strictly after proposed_start_time.",
            )
        )
    elif start_dt.date() != end_dt.date():
        violations.append(
            ValidationViolation(
                rule_code="VALID_TIME_RANGE",
                message="Appointment start and end times must fall on the same UTC calendar date.",
            )
        )
    elif (end_dt - start_dt).total_seconds() % 60 != 0:
        violations.append(
            ValidationViolation(
                rule_code="VALID_TIME_RANGE",
                message="Appointment duration must be in whole minutes.",
            )
        )
    elif protocol is not None and duration_minutes not in protocol.allowed_durations_minutes:
        violations.append(
            ValidationViolation(
                rule_code="VALID_TIME_RANGE",
                message=(
                    f"Duration {duration_minutes}m violates '{protocol.specialty}' protocol; "
                    f"allowed durations: {protocol.allowed_durations_minutes} minutes."
                ),
            )
        )

    # 7. Lead time & advance booking horizon
    if protocol is not None and end_dt > start_dt:
        checked_rules.append("BOOKING_WINDOW_AND_LEAD_TIME")
        required_lead_hours = (
            protocol.urgent_min_lead_time_hours
            if proposal.visit_type == VisitType.URGENT_REVIEW
            else protocol.min_lead_time_hours
        )
        earliest_allowed = now + timedelta(hours=required_lead_hours)
        latest_allowed = now + timedelta(days=protocol.max_advance_days)

        if start_dt < now:
            violations.append(
                ValidationViolation(
                    rule_code="BOOKING_WINDOW_AND_LEAD_TIME",
                    message=(
                        f"Proposed start time {start_dt.isoformat()} is in the past "
                        f"(reference UTC now: {now.isoformat()})."
                    ),
                )
            )
        elif start_dt < earliest_allowed:
            violations.append(
                ValidationViolation(
                    rule_code="BOOKING_WINDOW_AND_LEAD_TIME",
                    message=(
                        f"Proposed start time violates minimum lead time of "
                        f"{required_lead_hours}h for '{protocol.specialty}' "
                        f"({proposal.visit_type.value})."
                    ),
                )
            )
        elif start_dt > latest_allowed:
            violations.append(
                ValidationViolation(
                    rule_code="BOOKING_WINDOW_AND_LEAD_TIME",
                    message=(
                        f"Proposed start time exceeds maximum {protocol.max_advance_days}-day "
                        f"booking horizon for '{protocol.specialty}'."
                    ),
                )
            )

    # 8. Clinician working days & hours
    if clinician is not None and end_dt > start_dt and start_dt.date() == end_dt.date():
        checked_rules.append("WITHIN_WORKING_HOURS")
        work_days = parse_json_int_list(clinician.work_days_json)
        if start_dt.weekday() not in work_days:
            violations.append(
                ValidationViolation(
                    rule_code="WITHIN_WORKING_HOURS",
                    message=(
                        f"Clinician '{clinician.id}' does not work on weekday index "
                        f"{start_dt.weekday()} (allowed ISO weekdays: {work_days})."
                    ),
                )
            )
        start_total_min = start_dt.hour * 60 + start_dt.minute
        end_total_min = end_dt.hour * 60 + end_dt.minute
        work_start_min = clinician.work_start_hour * 60
        work_end_min = clinician.work_end_hour * 60
        if start_total_min < work_start_min or end_total_min > work_end_min:
            violations.append(
                ValidationViolation(
                    rule_code="WITHIN_WORKING_HOURS",
                    message=(
                        f"Proposed window {start_dt.strftime('%H:%M')}-{end_dt.strftime('%H:%M')} "
                        f"UTC falls outside clinician '{clinician.id}' working hours "
                        f"({clinician.work_start_hour:02d}:00-{clinician.work_end_hour:02d}:00 "
                        f"UTC)."
                    ),
                )
            )

    # 9. Referral authorization check
    requires_referral_check = proposal.action_type == ActionType.REFERRAL_BOOKING or (
        protocol is not None
        and protocol.requires_referral_for_new_visit
        and proposal.visit_type in (VisitType.INITIAL_CONSULT, VisitType.REFERRAL_CONSULT)
    )
    if requires_referral_check and patient is not None and clinician is not None:
        checked_rules.append("REFERRAL_AUTHORIZATION")
        if not clinician.accepting_referrals:
            violations.append(
                ValidationViolation(
                    rule_code="REFERRAL_AUTHORIZATION",
                    message=(
                        f"Clinician '{clinician.id}' ({clinician.display_name}) is not "
                        f"currently accepting new referrals."
                    ),
                )
            )
        authorized = parse_json_str_list(patient.referral_authorized_specialties_json)
        if normalized_specialty not in authorized:
            violations.append(
                ValidationViolation(
                    rule_code="REFERRAL_AUTHORIZATION",
                    message=(
                        f"Patient '{patient.id}' lacks active referral authorization for "
                        f"'{normalized_specialty}' (authorized: {authorized})."
                    ),
                )
            )

    # 10. Clinician double-booking check (committed appointments)
    if clinician is not None and end_dt > start_dt:
        checked_rules.append("NO_CLINICIAN_DOUBLE_BOOKING")
        clinician_conflict_stmt = select(Appointment).where(
            and_(
                Appointment.clinician_id == clinician.id,
                Appointment.status.in_(ACTIVE_APPOINTMENT_STATUSES),
                Appointment.start_time < end_dt,
                Appointment.end_time > start_dt,
            )
        )
        if proposal.target_appointment_id:
            clinician_conflict_stmt = clinician_conflict_stmt.where(
                Appointment.id != proposal.target_appointment_id
            )
        clinician_conflict = session.scalars(clinician_conflict_stmt).first()
        if clinician_conflict is not None:
            violations.append(
                ValidationViolation(
                    rule_code="NO_CLINICIAN_DOUBLE_BOOKING",
                    message=(
                        f"Clinician '{clinician.id}' already has active appointment "
                        f"'{clinician_conflict.id}' overlapping "
                        f"{clinician_conflict.start_time.isoformat()} - "
                        f"{clinician_conflict.end_time.isoformat()}."
                    ),
                )
            )

    # 11. Patient double-booking check (committed appointments)
    if patient is not None and end_dt > start_dt:
        checked_rules.append("NO_PATIENT_DOUBLE_BOOKING")
        patient_conflict_stmt = select(Appointment).where(
            and_(
                Appointment.patient_id == patient.id,
                Appointment.status.in_(ACTIVE_APPOINTMENT_STATUSES),
                Appointment.start_time < end_dt,
                Appointment.end_time > start_dt,
            )
        )
        if proposal.target_appointment_id:
            patient_conflict_stmt = patient_conflict_stmt.where(
                Appointment.id != proposal.target_appointment_id
            )
        patient_conflict = session.scalars(patient_conflict_stmt).first()
        if patient_conflict is not None:
            violations.append(
                ValidationViolation(
                    rule_code="NO_PATIENT_DOUBLE_BOOKING",
                    message=(
                        f"Patient '{patient.id}' already has active appointment "
                        f"'{patient_conflict.id}' overlapping "
                        f"{patient_conflict.start_time.isoformat()} - "
                        f"{patient_conflict.end_time.isoformat()}."
                    ),
                )
            )

    # 12. Advisory contention warning against other unreviewed pending approvals
    if clinician is not None and end_dt > start_dt:
        checked_rules.append("PENDING_PROPOSAL_CONTENTION")
        pending_stmt = select(PendingApproval).where(
            and_(
                PendingApproval.clinician_id == clinician.id,
                PendingApproval.status == ApprovalStatus.PENDING_APPROVAL.value,
                PendingApproval.proposed_start_time < end_dt,
                PendingApproval.proposed_end_time > start_dt,
            )
        )
        if exclude_approval_id:
            pending_stmt = pending_stmt.where(PendingApproval.id != exclude_approval_id)
        overlapping_pending = session.scalars(pending_stmt).first()
        if overlapping_pending is not None:
            warnings.append(
                ValidationViolation(
                    rule_code="PENDING_PROPOSAL_CONTENTION",
                    severity="warning",
                    message=(
                        f"Another unreviewed proposal ('{overlapping_pending.id}') overlaps "
                        f"this clinician slot. Only the first approved change will commit."
                    ),
                )
            )

    return ValidationResult(
        is_valid=len(violations) == 0,
        checked_rules=checked_rules,
        violations=violations,
        warnings=warnings,
    )
