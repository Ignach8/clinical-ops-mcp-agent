"""Structured JSON observability logger and Day-2 telemetry aggregation."""

from __future__ import annotations

import json
import logging
import math
import sys
from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from core.models import PendingApproval, RequestTelemetry
from core.schemas import MetricsSummaryResponse, OutcomeStatus, RequestTelemetryRecord


class JsonFormatter(logging.Formatter):
    """Formats log records as single-line structured JSON for SIEM / log aggregators."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        structured_payload = getattr(record, "structured_data", None)
        if isinstance(structured_payload, dict):
            payload.update(structured_payload)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_structured_logging(level: str = "INFO") -> logging.Logger:
    """Configure root/application structured JSON logger without duplicating handlers."""
    logger = logging.getLogger("clinical_ops.observability")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def emit_request_telemetry(
    session: Session,
    record: RequestTelemetryRecord,
    logger: logging.Logger | None = None,
) -> None:
    """Persist per-request Day-2 telemetry to SQLite and emit structured JSON log."""
    active_logger = logger or configure_structured_logging()
    log_fields: dict[str, object] = {
        "event": "clinical_ops_request_completed",
        "trace_id": record.trace_id,
        "model_name": record.model_name,
        "tool_calls_count": record.tool_calls_count,
        "steps_taken": record.steps_taken,
        "latency_ms": round(record.latency_ms, 2),
        "input_tokens": record.input_tokens,
        "output_tokens": record.output_tokens,
        "estimated_cost_usd": record.estimated_cost_usd,
        "outcome_status": record.outcome_status.value,
        "approval_id": record.approval_id,
    }
    active_logger.info(
        "Processed clinical operations request",
        extra={"structured_data": log_fields},
    )

    row = RequestTelemetry(
        trace_id=record.trace_id,
        model_name=record.model_name,
        tool_calls_count=record.tool_calls_count,
        steps_taken=record.steps_taken,
        latency_ms=round(record.latency_ms, 2),
        input_tokens=record.input_tokens,
        output_tokens=record.output_tokens,
        estimated_cost_usd=record.estimated_cost_usd,
        outcome_status=record.outcome_status.value,
        approval_id=record.approval_id,
        created_at=record.timestamp,
    )
    session.merge(row)
    session.flush()


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * pct) - 1))
    return round(ordered[idx], 2)


def compute_metrics_summary(session: Session) -> MetricsSummaryResponse:
    """Aggregate Day-2 operational telemetry across all recorded requests and approvals."""
    rows = list(session.scalars(select(RequestTelemetry)).all())
    total_requests = len(rows)

    latencies = [r.latency_ms for r in rows]
    total_tool_calls = sum(r.tool_calls_count for r in rows)
    total_input_tokens = sum(r.input_tokens for r in rows)
    total_output_tokens = sum(r.output_tokens for r in rows)
    total_cost = round(sum(r.estimated_cost_usd for r in rows), 6)

    outcome_counts: dict[str, int] = {status.value: 0 for status in OutcomeStatus}
    for row in rows:
        outcome_counts[row.outcome_status] = outcome_counts.get(row.outcome_status, 0) + 1

    approval_rows = session.execute(
        select(PendingApproval.status, func.count(PendingApproval.id)).group_by(
            PendingApproval.status
        )
    ).all()
    approvals_summary: dict[str, int] = {str(status): int(count) for status, count in approval_rows}

    avg_tools = round(total_tool_calls / total_requests, 2) if total_requests else 0.0
    avg_latency = round(sum(latencies) / total_requests, 2) if total_requests else 0.0
    p95_latency = _percentile(latencies, 0.95)
    cost_per_1k = round((total_cost / total_requests) * 1000.0, 4) if total_requests else 0.0

    return MetricsSummaryResponse(
        total_requests=total_requests,
        total_tool_calls=total_tool_calls,
        avg_tool_calls_per_request=avg_tools,
        avg_latency_ms=avg_latency,
        p95_latency_ms=p95_latency,
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
        total_estimated_cost_usd=total_cost,
        estimated_cost_per_1000_requests_usd=cost_per_1k,
        outcome_counts=outcome_counts,
        approvals_summary=approvals_summary,
    )
