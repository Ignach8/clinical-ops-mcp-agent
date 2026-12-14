"""FastAPI application factory, lifecycle management, and observability middleware."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import datetime

import uvicorn
from fastapi import FastAPI, Request, Response
from sqlalchemy import Engine

from agent.llm import LLMProvider, build_llm_provider
from agent.orchestrator import ClinicalOpsOrchestrator
from api.routes import router
from core.config import Settings, get_settings
from core.database import build_engine, create_session_factory, init_db, session_scope
from core.observability import configure_structured_logging
from core.seed import seed_database
from mcp_server.server import create_mcp_server


def create_app(
    *,
    settings: Settings | None = None,
    engine: Engine | None = None,
    llm_provider: LLMProvider | None = None,
    reference_now: datetime | None = None,
    logger: logging.Logger | None = None,
) -> FastAPI:
    """Build a fully wired FastAPI service with injected dependencies."""
    active_settings = settings or get_settings()
    active_logger = logger or configure_structured_logging(active_settings.log_level)
    active_engine = engine or build_engine(active_settings.database_url)
    session_factory = create_session_factory(active_engine)
    active_llm = llm_provider or build_llm_provider(active_settings)
    mcp_server = create_mcp_server(session_factory, reference_now=reference_now)
    orchestrator = ClinicalOpsOrchestrator(
        mcp_server=mcp_server,
        session_factory=session_factory,
        llm_provider=active_llm,
        max_steps=active_settings.agent_max_steps,
        logger=active_logger,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        init_db(active_engine)
        if active_settings.auto_seed_on_startup:
            with session_scope(session_factory) as session:
                seed_database(
                    session,
                    anchor_date=reference_now.date() if reference_now else None,
                )
        yield

    app = FastAPI(
        title="Clinical Operations MCP Agent",
        version="0.1.0",
        description=(
            "Regulated healthcare operations workflow embedding an LLM agent behind "
            "typed MCP tools, deterministic scheduling validators, HITL approval gates, "
            "and structured Day-2 observability."
        ),
        lifespan=lifespan,
    )

    app.state.settings = active_settings
    app.state.engine = active_engine
    app.state.session_factory = session_factory
    app.state.mcp_server = mcp_server
    app.state.orchestrator = orchestrator
    app.state.reference_now = reference_now
    app.state.logger = active_logger

    @app.middleware("http")
    async def trace_and_timing_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        incoming_trace = request.headers.get("X-Trace-Id")
        trace_id = incoming_trace.strip() if incoming_trace else f"trc-{uuid.uuid4().hex[:12]}"
        request.state.trace_id = trace_id

        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

        response.headers["X-Trace-Id"] = trace_id
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)

        active_logger.info(
            "HTTP request completed",
            extra={
                "structured_data": {
                    "event": "http_request",
                    "trace_id": trace_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "latency_ms": elapsed_ms,
                }
            },
        )
        return response

    app.include_router(router)
    return app


app = create_app()


def main() -> None:
    """CLI entrypoint (`clinical-ops-api`) to run the FastAPI server with uvicorn."""
    uvicorn.run("api.app:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    main()
