"""Shared pytest fixtures for deterministic isolated SQLite, MCP, and FastAPI testing."""

from __future__ import annotations

import logging
from collections.abc import Generator
from datetime import UTC, date, datetime

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from mcp.server import MCPServer
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from agent.llm import MockLLMProvider
from api.app import create_app
from core.config import Settings
from core.database import build_engine, create_session_factory, init_db, session_scope
from core.seed import next_business_day, seed_database
from mcp_server.server import create_mcp_server

# Fixed Monday 07:00 UTC anchor ensures all weekday/lead-time tests are 100% reproducible
FIXED_NOW = datetime(2026, 6, 1, 7, 0, tzinfo=UTC)


def business_day(offset: int) -> date:
    """Return the Nth business day after FIXED_NOW."""
    return next_business_day(FIXED_NOW.date(), offset)


@pytest.fixture
def db_engine() -> Generator[Engine, None, None]:
    engine = build_engine("sqlite:///:memory:")
    init_db(engine)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def session_factory(db_engine: Engine) -> sessionmaker[Session]:
    factory = create_session_factory(db_engine)
    with session_scope(factory) as session:
        seed_database(session, anchor_date=FIXED_NOW.date())
    return factory


@pytest.fixture
def mcp_server(session_factory: sessionmaker[Session]) -> MCPServer:
    return create_mcp_server(session_factory, reference_now=FIXED_NOW)


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        database_url="sqlite:///:memory:",
        mock_llm=True,
        agent_max_steps=5,
        auto_seed_on_startup=True,
        log_level="INFO",
    )


@pytest.fixture
def test_app(
    db_engine: Engine,
    test_settings: Settings,
) -> FastAPI:
    logger = logging.getLogger("clinical_ops.test_observability")
    return create_app(
        settings=test_settings,
        engine=db_engine,
        llm_provider=MockLLMProvider(),
        reference_now=FIXED_NOW,
        logger=logger,
    )


@pytest.fixture
def client(test_app: FastAPI) -> Generator[TestClient, None, None]:
    with TestClient(test_app) as test_client:
        yield test_client
