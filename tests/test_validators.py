"""Unit tests for the deterministic clinical scheduling and protocol rule engine."""

from __future__ import annotations

from datetime import UTC, datetime, time, timedelta

from sqlalchemy.orm import Session, sessionmaker

from core.database import session_scope
from core.schemas import ActionType, ProposeScheduleChangeInput, VisitType
from core.validators import validate_schedule_proposal
from tests.conftest import FIXED_NOW, business_day


def _dt(day_offset: int, hour: int, minute: int = 0) -> datetime:
    return datetime.combine(business_day(day_offset), time(hour, minute), tzinfo=UTC)


def test_valid_schedule_proposal_passes_all_rules(
    session_factory: sessionmaker[Session],
) -> None:
    proposal = ProposeScheduleChangeInput(
        action_type=ActionType.SCHEDULE,
        patient_id="PAT-1001",
        clinician_id="CLN-201",
        specialty="cardiology",
        visit_type=VisitType.FOLLOW_UP,
        proposed_start_time=_dt(1, 14, 0),
        proposed_end_time=_dt(1, 14, 30),
        rationale="Routine cardiology follow-up in open afternoon slot.",
        trace_id="trc-val-001",
    )
    with session_scope(session_factory) as session:
        result = validate_schedule_proposal(session, proposal, reference_now=FIXED_NOW)

    assert result.is_valid is True
    assert result.violations == []
    assert "NO_CLINICIAN_DOUBLE_BOOKING" in result.checked_rules
    assert "SPECIALTY_MATCH" in result.checked_rules
    assert "WITHIN_WORKING_HOURS" in result.checked_rules


def test_double_booking_clinician_is_rejected(
    session_factory: sessionmaker[Session],
) -> None:
    # Seeded APT-5002 occupies CLN-201 on business_day(1) 10:00-10:30 UTC
    proposal = ProposeScheduleChangeInput(
        action_type=ActionType.SCHEDULE,
        patient_id="PAT-1001",
        clinician_id="CLN-201",
        specialty="cardiology",
        visit_type=VisitType.FOLLOW_UP,
        proposed_start_time=_dt(1, 10, 0),
        proposed_end_time=_dt(1, 10, 30),
        rationale="Attempt to book already occupied clinician slot.",
        trace_id="trc-val-002",
    )
    with session_scope(session_factory) as session:
        result = validate_schedule_proposal(session, proposal, reference_now=FIXED_NOW)

    assert result.is_valid is False
    codes = {v.rule_code for v in result.violations}
    assert "NO_CLINICIAN_DOUBLE_BOOKING" in codes


def test_double_booking_patient_is_rejected(
    session_factory: sessionmaker[Session],
) -> None:
    # Seeded APT-5001 already has PAT-1001 booked on business_day(1) 09:00-09:30 UTC
    proposal = ProposeScheduleChangeInput(
        action_type=ActionType.SCHEDULE,
        patient_id="PAT-1001",
        clinician_id="CLN-202",
        specialty="cardiology",
        visit_type=VisitType.FOLLOW_UP,
        proposed_start_time=_dt(1, 9, 0),
        proposed_end_time=_dt(1, 9, 30),
        rationale="Attempt to overlap patient with existing appointment.",
        trace_id="trc-val-003",
    )
    with session_scope(session_factory) as session:
        result = validate_schedule_proposal(session, proposal, reference_now=FIXED_NOW)

    assert result.is_valid is False
    codes = {v.rule_code for v in result.violations}
    assert "NO_PATIENT_DOUBLE_BOOKING" in codes


def test_specialty_mismatch_is_rejected(
    session_factory: sessionmaker[Session],
) -> None:
    # CLN-203 practices neurology, not cardiology
    proposal = ProposeScheduleChangeInput(
        action_type=ActionType.SCHEDULE,
        patient_id="PAT-1001",
        clinician_id="CLN-203",
        specialty="cardiology",
        visit_type=VisitType.FOLLOW_UP,
        proposed_start_time=_dt(2, 11, 0),
        proposed_end_time=_dt(2, 11, 30),
        rationale="Mismatched clinician specialty test.",
        trace_id="trc-val-004",
    )
    with session_scope(session_factory) as session:
        result = validate_schedule_proposal(session, proposal, reference_now=FIXED_NOW)

    assert result.is_valid is False
    codes = {v.rule_code for v in result.violations}
    assert "SPECIALTY_MATCH" in codes


def test_outside_working_hours_and_weekend_are_rejected(
    session_factory: sessionmaker[Session],
) -> None:
    # After-hours (18:00-18:30 UTC; CLN-201 ends at 17:00 UTC)
    after_hours = ProposeScheduleChangeInput(
        action_type=ActionType.SCHEDULE,
        patient_id="PAT-1001",
        clinician_id="CLN-201",
        specialty="cardiology",
        visit_type=VisitType.FOLLOW_UP,
        proposed_start_time=_dt(1, 18, 0),
        proposed_end_time=_dt(1, 18, 30),
        rationale="After-hours booking attempt.",
        trace_id="trc-val-005",
    )
    # Saturday 2026-06-06 10:00 UTC (weekday index 5)
    saturday_start = datetime(2026, 6, 6, 10, 0, tzinfo=UTC)
    weekend = ProposeScheduleChangeInput(
        action_type=ActionType.SCHEDULE,
        patient_id="PAT-1001",
        clinician_id="CLN-201",
        specialty="cardiology",
        visit_type=VisitType.FOLLOW_UP,
        proposed_start_time=saturday_start,
        proposed_end_time=saturday_start + timedelta(minutes=30),
        rationale="Weekend booking attempt.",
        trace_id="trc-val-006",
    )

    with session_scope(session_factory) as session:
        res_after = validate_schedule_proposal(session, after_hours, reference_now=FIXED_NOW)
        res_weekend = validate_schedule_proposal(session, weekend, reference_now=FIXED_NOW)

    assert res_after.is_valid is False
    assert "WITHIN_WORKING_HOURS" in {v.rule_code for v in res_after.violations}
    assert res_weekend.is_valid is False
    assert "WITHIN_WORKING_HOURS" in {v.rule_code for v in res_weekend.violations}


def test_referral_authorization_and_clinician_acceptance_enforced(
    session_factory: sessionmaker[Session],
) -> None:
    # PAT-1003 only holds primary_care authorization (no cardiology referral)
    missing_patient_auth = ProposeScheduleChangeInput(
        action_type=ActionType.REFERRAL_BOOKING,
        patient_id="PAT-1003",
        clinician_id="CLN-201",
        specialty="cardiology",
        visit_type=VisitType.REFERRAL_CONSULT,
        proposed_start_time=_dt(2, 13, 0),
        proposed_end_time=_dt(2, 13, 30),
        rationale="Referral booking without patient authorization.",
        trace_id="trc-val-007",
    )
    # PAT-1002 has cardiology referral, but CLN-202 has accepting_referrals=False
    closed_clinician = ProposeScheduleChangeInput(
        action_type=ActionType.REFERRAL_BOOKING,
        patient_id="PAT-1002",
        clinician_id="CLN-202",
        specialty="cardiology",
        visit_type=VisitType.REFERRAL_CONSULT,
        proposed_start_time=_dt(2, 13, 0),
        proposed_end_time=_dt(2, 13, 30),
        rationale="Referral booking to clinician not accepting referrals.",
        trace_id="trc-val-008",
    )

    with session_scope(session_factory) as session:
        r1 = validate_schedule_proposal(session, missing_patient_auth, reference_now=FIXED_NOW)
        r2 = validate_schedule_proposal(session, closed_clinician, reference_now=FIXED_NOW)

    assert r1.is_valid is False
    assert "REFERRAL_AUTHORIZATION" in {v.rule_code for v in r1.violations}
    assert r2.is_valid is False
    assert "REFERRAL_AUTHORIZATION" in {v.rule_code for v in r2.violations}


def test_protocol_duration_and_lead_time_rules(
    session_factory: sessionmaker[Session],
) -> None:
    # Neurology requires 45 or 60 minutes (30 minutes violates protocol)
    bad_duration = ProposeScheduleChangeInput(
        action_type=ActionType.SCHEDULE,
        patient_id="PAT-1002",
        clinician_id="CLN-203",
        specialty="neurology",
        visit_type=VisitType.FOLLOW_UP,
        proposed_start_time=_dt(2, 10, 0),
        proposed_end_time=_dt(2, 10, 30),
        rationale="Invalid 30m neurology slot.",
        trace_id="trc-val-009",
    )
    # Standard cardiology requires >= 2h lead time; FIXED_NOW is Monday 07:00 UTC -> 08:00 is 1h
    short_lead_standard = ProposeScheduleChangeInput(
        action_type=ActionType.SCHEDULE,
        patient_id="PAT-1001",
        clinician_id="CLN-201",
        specialty="cardiology",
        visit_type=VisitType.FOLLOW_UP,
        proposed_start_time=datetime(2026, 6, 1, 8, 0, tzinfo=UTC),
        proposed_end_time=datetime(2026, 6, 1, 8, 30, tzinfo=UTC),
        rationale="Insufficient lead time for standard follow-up.",
        trace_id="trc-val-010",
    )
    # Same slot as URGENT_REVIEW satisfies cardiology urgent_min_lead_time_hours=0
    short_lead_urgent = short_lead_standard.model_copy(
        update={"visit_type": VisitType.URGENT_REVIEW}
    )

    with session_scope(session_factory) as session:
        res_dur = validate_schedule_proposal(session, bad_duration, reference_now=FIXED_NOW)
        res_std = validate_schedule_proposal(session, short_lead_standard, reference_now=FIXED_NOW)
        res_urg = validate_schedule_proposal(session, short_lead_urgent, reference_now=FIXED_NOW)

    assert res_dur.is_valid is False
    assert "VALID_TIME_RANGE" in {v.rule_code for v in res_dur.violations}
    assert res_std.is_valid is False
    assert "BOOKING_WINDOW_AND_LEAD_TIME" in {v.rule_code for v in res_std.violations}
    assert res_urg.is_valid is True


def test_reschedule_excludes_target_appointment_from_self_conflict(
    session_factory: sessionmaker[Session],
) -> None:
    # Shift APT-5001 (09:00-09:30) slightly to 09:15-09:45 (overlaps only itself!)
    proposal = ProposeScheduleChangeInput(
        action_type=ActionType.RESCHEDULE,
        patient_id="PAT-1001",
        clinician_id="CLN-201",
        specialty="cardiology",
        visit_type=VisitType.FOLLOW_UP,
        proposed_start_time=_dt(1, 9, 15),
        proposed_end_time=_dt(1, 9, 45),
        target_appointment_id="APT-5001",
        rationale="Minor 15-minute shift of existing appointment.",
        trace_id="trc-val-011",
    )
    with session_scope(session_factory) as session:
        result = validate_schedule_proposal(session, proposal, reference_now=FIXED_NOW)

    assert result.is_valid is True
