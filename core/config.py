"""Application configuration powered by Pydantic Settings."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Reference USD pricing per 1,000,000 tokens (input, output)
MODEL_PRICING_PER_MILLION: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "mock-llm-v1": (0.15, 0.60),
}


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    database_url: str = Field(
        default="sqlite:///./clinical_ops.db",
        description="SQLAlchemy database URL for the clinical System of Record.",
    )
    mock_llm: bool = Field(
        default=True,
        description="Use deterministic offline MockLLMProvider instead of live LLM APIs.",
    )
    llm_provider: Literal["auto", "gemini", "openai"] = Field(
        default="auto",
        description="LLM provider selection when mock_llm is False.",
    )
    gemini_api_key: str | None = Field(default=None)
    gemini_model: str = Field(default="gemini-2.5-flash")
    openai_api_key: str | None = Field(default=None)
    openai_model: str = Field(default="gpt-4o-mini")

    agent_max_steps: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Hard circuit-breaker limit on agent reasoning/tool-calling steps.",
    )
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0)
    auto_seed_on_startup: bool = Field(default=True)
    log_level: str = Field(default="INFO")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings()


def estimate_cost_usd(model_name: str, input_tokens: int, output_tokens: int) -> float:
    """Compute estimated USD token cost using known provider rate cards."""
    in_rate, out_rate = MODEL_PRICING_PER_MILLION.get(model_name, (0.15, 0.60))
    cost = (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0
    return round(cost, 6)
