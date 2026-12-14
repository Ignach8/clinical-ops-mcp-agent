"""Clinical Operations MCP Server implemented with the official `mcp` Python SDK.

Exposes strictly typed read-only clinical lookup tools and a single write-proposal
tool (`propose_schedule_change`) that enforces deterministic rules and stages
`PENDING_APPROVAL` records without ever mutating the appointments table directly.
"""

from __future__ import annotations

import argparse
from datetime import date, datetime
from typing import Literal

from mcp import types
from mcp.server import MCPServer
from sqlalchemy.orm import Session, sessionmaker

from core import service
from core.config import get_settings
from core.database import build_engine, create_session_factory, init_db, session_scope
from core.schemas import (
    ActionType,
    CheckClinicianAvailabilityInput,
    CheckClinicianAvailabilityOutput,
    GetProtocolConstraintsInput,
    GetProtocolConstraintsOutput,
    ProposeScheduleChangeInput,
    ProposeScheduleChangeOutput,
    SearchPatientAppointmentsInput,
    SearchPatientAppointmentsOutput,
    VisitType,
)
from core.seed import seed_database


def create_mcp_server(
    session_factory: sessionmaker[Session],
    *,
    reference_now: datetime | None = None,
) -> MCPServer:
    """Create and configure the Clinical Operations MCP server bound to a session factory."""
    server = MCPServer(
        name="clinical-ops-mcp-server",
        version="0.1.0",
        instructions=(
            "Regulated clinical operations MCP server. Use read-only tools to inspect "
            "patient schedules, clinician availability, and specialty protocols. "
            "All schedule changes MUST go through `propose_schedule_change`, which "
            "validates deterministic clinical rules and stages a PENDING_APPROVAL "
            "checkpoint for human review."
        ),
    )

    @server.tool(
        name="search_patient_appointments",
        description=(
            "Read-only lookup of a synthetic de-identified patient's clinical profile, "
            "authorized referral specialties, and existing appointments."
        ),
        annotations=types.ToolAnnotations(
            title="Search Patient Appointments",
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    def search_patient_appointments(
        patient_id: str,
        include_inactive: bool = False,
    ) -> SearchPatientAppointmentsOutput:
        params = SearchPatientAppointmentsInput(
            patient_id=patient_id,
            include_inactive=include_inactive,
        )
        with session_scope(session_factory) as session:
            return service.search_patient_appointments(session, params)

    @server.tool(
        name="check_clinician_availability",
        description=(
            "Read-only search for open bookable UTC appointment slots for active "
            "clinicians matching a specialty on a given ISO date (YYYY-MM-DD)."
        ),
        annotations=types.ToolAnnotations(
            title="Check Clinician Availability",
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    def check_clinician_availability(
        specialty: str,
        target_date: str,
        clinician_id: str | None = None,
        duration_minutes: int = 30,
    ) -> CheckClinicianAvailabilityOutput:
        params = CheckClinicianAvailabilityInput(
            specialty=specialty,
            target_date=date.fromisoformat(target_date),
            clinician_id=clinician_id,
            duration_minutes=duration_minutes,
        )
        with session_scope(session_factory) as session:
            return service.check_clinician_availability(
                session,
                params,
                reference_now=reference_now,
            )

    @server.tool(
        name="get_protocol_constraints",
        description=(
            "Read-only lookup of deterministic clinical scheduling protocol rules "
            "(referral requirements, allowed slot durations, lead times, HITL policy) "
            "for a given specialty."
        ),
        annotations=types.ToolAnnotations(
            title="Get Protocol Constraints",
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    def get_protocol_constraints(
        specialty: str,
        visit_type: VisitType | None = None,
    ) -> GetProtocolConstraintsOutput:
        params = GetProtocolConstraintsInput(specialty=specialty, visit_type=visit_type)
        return service.get_protocol_constraints(params)

    @server.tool(
        name="propose_schedule_change",
        description=(
            "Write-proposal tool (NEVER mutates appointments directly). Validates all "
            "deterministic clinical rules (no double-booking, valid specialty match, "
            "working hours, referral authorization, protocol duration/lead time) and "
            "creates a PENDING_APPROVAL checkpoint requiring explicit human approval."
        ),
        annotations=types.ToolAnnotations(
            title="Propose Schedule Change (HITL Gate)",
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=False,
            openWorldHint=False,
        ),
    )
    def propose_schedule_change(
        action_type: ActionType,
        patient_id: str,
        clinician_id: str,
        specialty: str,
        proposed_start_time: str,
        proposed_end_time: str,
        rationale: str,
        visit_type: VisitType = VisitType.FOLLOW_UP,
        target_appointment_id: str | None = None,
        trace_id: str = "untracked",
    ) -> ProposeScheduleChangeOutput:
        proposal = ProposeScheduleChangeInput(
            action_type=action_type,
            patient_id=patient_id,
            clinician_id=clinician_id,
            specialty=specialty,
            visit_type=visit_type,
            proposed_start_time=datetime.fromisoformat(proposed_start_time),
            proposed_end_time=datetime.fromisoformat(proposed_end_time),
            target_appointment_id=target_appointment_id,
            rationale=rationale,
            trace_id=trace_id,
        )
        with session_scope(session_factory) as session:
            return service.propose_schedule_change(
                session,
                proposal,
                reference_now=reference_now,
                requested_by="clinical-ops-mcp-agent",
            )

    return server


def main() -> None:
    """Run the Clinical Operations MCP server standalone over stdio or streamable-http."""
    parser = argparse.ArgumentParser(description="Clinical Operations MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
        help="MCP transport protocol (default: stdio).",
    )
    args = parser.parse_args()

    settings = get_settings()
    engine = build_engine(settings.database_url)
    init_db(engine)
    factory = create_session_factory(engine)
    if settings.auto_seed_on_startup:
        with session_scope(factory) as session:
            seed_database(session)

    transport: Literal["stdio", "streamable-http"] = args.transport
    mcp_server = create_mcp_server(factory)
    mcp_server.run(transport=transport)


if __name__ == "__main__":
    main()
