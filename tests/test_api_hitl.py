"""End-to-end FastAPI tests covering HITL approve/reject, TOCTOU conflict, and observability."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, time

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from core.database import session_scope
from core.models import Appointment, AuditLog, PendingApproval
from core.observability import JsonFormatter
from core.schemas import ActionType, ProposeScheduleChangeInput, VisitType
from core.service import propose_schedule_change
from tests.conftest import FIXED_NOW, business_day


class _ListHandler(logging.Handler):
    """In-memory logging handler capturing formatted JSON observability lines."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[str] = []
        self.setFormatter(JsonFormatter())

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(self.format(record))


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["mock_llm"] is True
    assert body["agent_max_steps"] == 5
    assert "X-Trace-Id" in resp.headers


def test_end_to_end_hitl_approval_flow(client: TestClient) -> None:
    target_day = business_day(2).isoformat()
    process_resp = client.post(
        "/requests/process",
        headers={"X-Trace-Id": "trc-api-approve-001"},
        json={
            "request_text": (
                f"Reschedule PAT-1001 cardiology appointment APT-5001 "
                f"to {target_day} 14:00 with CLN-201"
            )
        },
    )
    assert process_resp.status_code == 200
    data = process_resp.json()
    assert data["trace_id"] == "trc-api-approve-001"
    assert data["final_state"] == "PAUSED_FOR_HITL"
    assert data["outcome_status"] == "PENDING_HUMAN_APPROVAL"
    assert data["requires_human_approval"] is True
    approval_id = data["approval_id"]
    assert approval_id is not None

    # Confirm appointment has NOT been mutated before human approval
    factory: sessionmaker[Session] = client.app.state.session_factory  # type: ignore[attr-defined]
    with session_scope(factory) as session:
        appt_before = session.get(Appointment, "APT-5001")
    assert appt_before is not None
    assert appt_before.start_time.date() == business_day(1)
    assert appt_before.status == "scheduled"

    # Operator views pending queue
    pending_resp = client.get("/approvals/pending")
    assert pending_resp.status_code == 200
    pending_ids = [item["approval_id"] for item in pending_resp.json()["items"]]
    assert approval_id in pending_ids

    # Human operator explicitly approves the change
    approve_resp = client.post(
        f"/approvals/{approval_id}/approve",
        json={
            "reviewer_id": "nurse-coord-42",
            "comment": "Verified patient availability over phone.",
        },
    )
    assert approve_resp.status_code == 200
    approve_data = approve_resp.json()
    assert approve_data["status"] == "APPROVED"
    assert approve_data["committed_appointment_id"] == "APT-5001"
    assert approve_data["reviewed_by"] == "nurse-coord-42"

    # Appointment is now atomically updated in System of Record
    with session_scope(factory) as session:
        appt_after = session.get(Appointment, "APT-5001")
        audit_events = list(
            session.scalars(
                select(AuditLog).where(AuditLog.trace_id == "trc-api-approve-001")
            ).all()
        )
    assert appt_after is not None
    assert appt_after.status == "rescheduled"
    assert appt_after.start_time == datetime.combine(business_day(2), time(14, 0), tzinfo=UTC)
    assert any(ev.event_type == "APPROVAL_COMMITTED" for ev in audit_events)

    # Attempting to approve a finalized proposal a second time returns 400
    repeat_resp = client.post(f"/approvals/{approval_id}/approve")
    assert repeat_resp.status_code == 400


def test_end_to_end_hitl_rejection_flow(client: TestClient) -> None:
    target_day = business_day(2).isoformat()
    process_resp = client.post(
        "/requests/process",
        json={
            "request_text": (
                f"Book a cardiology referral for PAT-1002 with CLN-201 on {target_day} 15:00"
            )
        },
    )
    assert process_resp.status_code == 200
    approval_id = process_resp.json()["approval_id"]
    assert approval_id is not None

    factory: sessionmaker[Session] = client.app.state.session_factory  # type: ignore[attr-defined]
    with session_scope(factory) as session:
        before_count = len(list(session.scalars(select(Appointment)).all()))

    reject_resp = client.post(
        f"/approvals/{approval_id}/reject",
        json={"reviewer_id": "ops-lead-07", "comment": "Patient requested telehealth instead."},
    )
    assert reject_resp.status_code == 200
    assert reject_resp.json()["status"] == "REJECTED"
    assert reject_resp.json()["committed_appointment_id"] is None

    # No appointment created; proposal no longer in pending queue
    with session_scope(factory) as session:
        after_count = len(list(session.scalars(select(Appointment)).all()))
    assert after_count == before_count

    pending_ids = [item["approval_id"] for item in client.get("/approvals/pending").json()["items"]]
    assert approval_id not in pending_ids


def test_toctou_conflict_on_commit_prevents_double_booking(client: TestClient) -> None:
    """Two proposals for the same slot: first approves, second fails with 409 Conflict."""
    factory: sessionmaker[Session] = client.app.state.session_factory  # type: ignore[attr-defined]
    slot_start = datetime.combine(business_day(2), time(11, 0), tzinfo=UTC)
    slot_end = datetime.combine(business_day(2), time(11, 30), tzinfo=UTC)

    with session_scope(factory) as session:
        p1 = propose_schedule_change(
            session,
            ProposeScheduleChangeInput(
                action_type=ActionType.SCHEDULE,
                patient_id="PAT-1001",
                clinician_id="CLN-201",
                specialty="cardiology",
                visit_type=VisitType.FOLLOW_UP,
                proposed_start_time=slot_start,
                proposed_end_time=slot_end,
                rationale="First competing booking for CLN-201 11:00 slot.",
                trace_id="trc-toctou-1",
            ),
            reference_now=FIXED_NOW,
        )
        p2 = propose_schedule_change(
            session,
            ProposeScheduleChangeInput(
                action_type=ActionType.REFERRAL_BOOKING,
                patient_id="PAT-1002",
                clinician_id="CLN-201",
                specialty="cardiology",
                visit_type=VisitType.REFERRAL_CONSULT,
                proposed_start_time=slot_start,
                proposed_end_time=slot_end,
                rationale="Second competing booking for CLN-201 11:00 slot.",
                trace_id="trc-toctou-2",
            ),
            reference_now=FIXED_NOW,
        )

    assert p1.accepted is True and p1.approval_id is not None
    assert p2.accepted is True and p2.approval_id is not None
    # Second proposal should carry an advisory contention warning
    assert any(w.rule_code == "PENDING_PROPOSAL_CONTENTION" for w in p2.validation.warnings)

    first_approve = client.post(f"/approvals/{p1.approval_id}/approve")
    assert first_approve.status_code == 200

    # Second approval must fail with 409 Conflict via atomic TOCTOU re-validation
    second_approve = client.post(f"/approvals/{p2.approval_id}/approve")
    assert second_approve.status_code == 409
    detail = second_approve.json()["detail"]
    assert detail["status"] == "CONFLICT_ON_COMMIT"
    assert any(v["rule_code"] == "NO_CLINICIAN_DOUBLE_BOOKING" for v in detail["violations"])

    # Verify conflict status & audit log were persisted (not rolled back!)
    with session_scope(factory) as session:
        stale_approval = session.get(PendingApproval, p2.approval_id)
        conflict_audits = list(
            session.scalars(
                select(AuditLog).where(
                    AuditLog.trace_id == "trc-toctou-2",
                    AuditLog.event_type == "APPROVAL_CONFLICT",
                )
            ).all()
        )
    assert stale_approval is not None
    assert stale_approval.status == "CONFLICT_ON_COMMIT"
    assert len(conflict_audits) == 1


def test_day2_structured_json_logging_and_metrics_summary(client: TestClient) -> None:
    logger: logging.Logger = client.app.state.logger  # type: ignore[attr-defined]
    capture = _ListHandler()
    logger.addHandler(capture)
    try:
        r1 = client.post(
            "/requests/process",
            headers={"X-Trace-Id": "trc-obs-001"},
            json={"request_text": "List current appointments for PAT-1001"},
        )
        assert r1.status_code == 200

        target_day = business_day(3).isoformat()
        r2 = client.post(
            "/requests/process",
            headers={"X-Trace-Id": "trc-obs-002"},
            json={
                "request_text": (
                    f"Schedule cardiology follow-up for PAT-1001 with CLN-201 on {target_day} 10:00"
                )
            },
        )
        assert r2.status_code == 200
    finally:
        logger.removeHandler(capture)

    parsed_logs = [json.loads(line) for line in capture.records]
    request_logs = [
        entry for entry in parsed_logs if entry.get("event") == "clinical_ops_request_completed"
    ]
    assert len(request_logs) == 2

    required_fields = {
        "trace_id",
        "tool_calls_count",
        "latency_ms",
        "input_tokens",
        "output_tokens",
        "estimated_cost_usd",
        "outcome_status",
    }
    for entry in request_logs:
        assert required_fields.issubset(entry.keys())
        assert entry["input_tokens"] > 0
        assert entry["output_tokens"] > 0
        assert entry["latency_ms"] >= 0.0

    metrics_resp = client.get("/metrics/summary")
    assert metrics_resp.status_code == 200
    metrics = metrics_resp.json()
    assert metrics["total_requests"] == 2
    assert metrics["total_tool_calls"] >= 4
    assert metrics["outcome_counts"]["COMPLETED_READ_ONLY"] == 1
    assert metrics["outcome_counts"]["PENDING_HUMAN_APPROVAL"] == 1
    assert metrics["approvals_summary"]["PENDING_APPROVAL"] == 1
    assert metrics["estimated_cost_per_1000_requests_usd"] > 0.0


def test_unknown_approval_returns_404(client: TestClient) -> None:
    assert client.post("/approvals/APR-DOESNOTEXIST/approve").status_code == 404
    assert client.post("/approvals/APR-DOESNOTEXIST/reject").status_code == 404


def test_hitl_cancellation_flow_and_seed_idempotency(client: TestClient) -> None:
    from core.seed import seed_database

    factory: sessionmaker[Session] = client.app.state.session_factory  # type: ignore[attr-defined]
    # Re-seeding an already populated database must be a clean no-op
    with session_scope(factory) as session:
        counts = seed_database(session, anchor_date=FIXED_NOW.date())
    assert counts == {"patients": 0, "clinicians": 0, "appointments": 0}

    cancel_resp = client.post(
        "/requests/process",
        json={"request_text": "Cancel appointment APT-5003 for PAT-1003"},
    )
    assert cancel_resp.status_code == 200
    body = cancel_resp.json()
    assert body["outcome_status"] == "PENDING_HUMAN_APPROVAL"
    approval_id = body["approval_id"]
    assert approval_id is not None

    approve_resp = client.post(
        f"/approvals/{approval_id}/approve",
        json={"reviewer_id": "ops-coord-99", "comment": "Patient confirmed cancellation."},
    )
    assert approve_resp.status_code == 200
    assert approve_resp.json()["committed_appointment_id"] == "APT-5003"

    with session_scope(factory) as session:
        cancelled_appt = session.get(Appointment, "APT-5003")
    assert cancelled_appt is not None
    assert cancelled_appt.status == "cancelled"

    history_resp = client.get("/approvals/pending", params={"include_all": "true"})
    assert history_resp.status_code == 200
    assert any(
        item["approval_id"] == approval_id and item["status"] == "APPROVED"
        for item in history_resp.json()["items"]
    )
