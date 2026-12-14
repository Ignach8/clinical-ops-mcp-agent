"""Synthetic, strictly de-identified clinical operations seed generator.

All entities use synthetic aliases, tokenized MRNs, and age brackets (zero real PHI).
All seeded appointments are placed on future business days relative to the anchor date
so validation rules remain reproducible on any calendar day in CI or local execution.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, time, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from core.config import get_settings
from core.database import build_engine, create_session_factory, init_db, session_scope
from core.models import Appointment, Clinician, Patient
from core.schemas import AppointmentStatus, VisitType


def next_business_day(anchor: date, business_days_ahead: int = 1) -> date:
    """Return the date N business days (Mon-Fri) strictly after `anchor`."""
    current = anchor
    added = 0
    while added < business_days_ahead:
        current += timedelta(days=1)
        if current.weekday() < 5:
            added += 1
    return current


def seed_database(session: Session, *, anchor_date: date | None = None) -> dict[str, int]:
    """Populate SQLite with realistic synthetic patients, clinicians, and appointments.

    Idempotent: skips seeding if patients already exist.
    """
    existing_patient = session.scalars(select(Patient).limit(1)).first()
    if existing_patient is not None:
        return {"patients": 0, "clinicians": 0, "appointments": 0}

    base_date = anchor_date or datetime.now(UTC).date()
    day_1 = next_business_day(base_date, 1)
    day_2 = next_business_day(base_date, 2)
    day_3 = next_business_day(base_date, 3)

    patients = [
        Patient(
            id="PAT-1001",
            mrn_token="MRN-SYN-1001",
            display_alias="Synthetic Patient Alpha-1001",
            age_bracket="50-59",
            primary_specialty="cardiology",
            risk_tier="priority",
            referral_authorized_specialties_json=json.dumps(["cardiology", "primary_care"]),
        ),
        Patient(
            id="PAT-1002",
            mrn_token="MRN-SYN-1002",
            display_alias="Synthetic Patient Beta-1002",
            age_bracket="60-69",
            primary_specialty="neurology",
            risk_tier="high_acuity",
            referral_authorized_specialties_json=json.dumps(
                ["neurology", "cardiology", "primary_care"]
            ),
        ),
        Patient(
            id="PAT-1003",
            mrn_token="MRN-SYN-1003",
            display_alias="Synthetic Patient Gamma-1003",
            age_bracket="30-39",
            primary_specialty="primary_care",
            risk_tier="standard",
            referral_authorized_specialties_json=json.dumps(["primary_care"]),
        ),
        Patient(
            id="PAT-1004",
            mrn_token="MRN-SYN-1004",
            display_alias="Synthetic Patient Delta-1004",
            age_bracket="70-79",
            primary_specialty="oncology",
            risk_tier="high_acuity",
            referral_authorized_specialties_json=json.dumps(["oncology", "cardiology"]),
        ),
        Patient(
            id="PAT-1005",
            mrn_token="MRN-SYN-1005",
            display_alias="Synthetic Patient Epsilon-1005",
            age_bracket="40-49",
            primary_specialty="orthopedics",
            risk_tier="standard",
            referral_authorized_specialties_json=json.dumps(["orthopedics", "primary_care"]),
        ),
    ]

    clinicians = [
        Clinician(
            id="CLN-201",
            display_name="Dr. Elena Vance (Synth)",
            specialty="cardiology",
            clinic_location="Heart & Vascular Pavilion - Suite 301",
            work_days_json=json.dumps([0, 1, 2, 3, 4]),
            work_start_hour=8,
            work_end_hour=17,
            slot_duration_minutes=30,
            accepting_referrals=True,
            active=True,
        ),
        Clinician(
            id="CLN-202",
            display_name="Dr. Marcus Chen (Synth)",
            specialty="cardiology",
            clinic_location="Heart & Vascular Pavilion - Suite 304",
            work_days_json=json.dumps([0, 1, 2, 3, 4]),
            work_start_hour=9,
            work_end_hour=16,
            slot_duration_minutes=30,
            accepting_referrals=False,
            active=True,
        ),
        Clinician(
            id="CLN-203",
            display_name="Dr. Priya Nair (Synth)",
            specialty="neurology",
            clinic_location="Neurosciences Wing - Suite 410",
            work_days_json=json.dumps([0, 1, 2, 3, 4]),
            work_start_hour=8,
            work_end_hour=16,
            slot_duration_minutes=45,
            accepting_referrals=True,
            active=True,
        ),
        Clinician(
            id="CLN-204",
            display_name="Dr. Samuel Okafor (Synth)",
            specialty="primary_care",
            clinic_location="Outpatient Clinic North - Suite 110",
            work_days_json=json.dumps([0, 1, 2, 3, 4]),
            work_start_hour=8,
            work_end_hour=17,
            slot_duration_minutes=30,
            accepting_referrals=True,
            active=True,
        ),
        Clinician(
            id="CLN-205",
            display_name="Dr. Hannah Brooks (Synth)",
            specialty="oncology",
            clinic_location="Comprehensive Cancer Center - Suite 502",
            work_days_json=json.dumps([0, 1, 2, 3, 4]),
            work_start_hour=9,
            work_end_hour=17,
            slot_duration_minutes=45,
            accepting_referrals=True,
            active=True,
        ),
        Clinician(
            id="CLN-206",
            display_name="Dr. Lucas Meyer (Synth)",
            specialty="orthopedics",
            clinic_location="Musculoskeletal Clinic - Suite 205",
            work_days_json=json.dumps([0, 2, 4]),
            work_start_hour=8,
            work_end_hour=15,
            slot_duration_minutes=30,
            accepting_referrals=True,
            active=True,
        ),
    ]

    appointments = [
        Appointment(
            id="APT-5001",
            patient_id="PAT-1001",
            clinician_id="CLN-201",
            specialty="cardiology",
            visit_type=VisitType.FOLLOW_UP.value,
            start_time=datetime.combine(day_1, time(9, 0), tzinfo=UTC),
            end_time=datetime.combine(day_1, time(9, 30), tzinfo=UTC),
            status=AppointmentStatus.SCHEDULED.value,
            notes="Routine synthetic cardiology follow-up.",
        ),
        Appointment(
            id="APT-5002",
            patient_id="PAT-1002",
            clinician_id="CLN-201",
            specialty="cardiology",
            visit_type=VisitType.REFERRAL_CONSULT.value,
            start_time=datetime.combine(day_1, time(10, 0), tzinfo=UTC),
            end_time=datetime.combine(day_1, time(10, 30), tzinfo=UTC),
            status=AppointmentStatus.SCHEDULED.value,
            notes="Pre-booked slot occupying CLN-201 at 10:00 UTC on day_1.",
        ),
        Appointment(
            id="APT-5003",
            patient_id="PAT-1003",
            clinician_id="CLN-204",
            specialty="primary_care",
            visit_type=VisitType.FOLLOW_UP.value,
            start_time=datetime.combine(day_2, time(11, 0), tzinfo=UTC),
            end_time=datetime.combine(day_2, time(11, 30), tzinfo=UTC),
            status=AppointmentStatus.SCHEDULED.value,
            notes="Annual preventive primary care check-in.",
        ),
        Appointment(
            id="APT-5004",
            patient_id="PAT-1004",
            clinician_id="CLN-205",
            specialty="oncology",
            visit_type=VisitType.FOLLOW_UP.value,
            start_time=datetime.combine(day_3, time(13, 0), tzinfo=UTC),
            end_time=datetime.combine(day_3, time(13, 45), tzinfo=UTC),
            status=AppointmentStatus.SCHEDULED.value,
            notes="Scheduled synthetic oncology treatment review.",
        ),
    ]

    session.add_all(patients)
    session.add_all(clinicians)
    session.flush()
    session.add_all(appointments)
    session.flush()

    return {
        "patients": len(patients),
        "clinicians": len(clinicians),
        "appointments": len(appointments),
    }


def main() -> None:
    """CLI entrypoint (`clinical-ops-seed`) to initialize and seed the SQLite database."""
    settings = get_settings()
    engine = build_engine(settings.database_url)
    init_db(engine)
    factory = create_session_factory(engine)
    with session_scope(factory) as session:
        counts = seed_database(session)
    print(f"Database initialized ({settings.database_url}). Seeded: {counts}")


if __name__ == "__main__":
    main()
