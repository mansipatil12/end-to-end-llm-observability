"""Centralized app configuration, loaded from environment / .env."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM provider
    anthropic_api_key: str = ""
    llm_model: str = "claude-opus-4-8"
    llm_max_tokens: int = 1024

    # OTel resource identity
    otel_service_name: str = "llm-observability-demo"
    otel_environment: str = "development"

    # OTel exporter: "console" | "otlp"
    otel_exporter: str = "console"
    otel_exporter_otlp_endpoint: str = "http://localhost:4318/v1/traces"

    # Cost estimation ($/token) — replace with the model's published pricing
    llm_prompt_cost_per_token: float = 0.000005
    llm_completion_cost_per_token: float = 0.000025


settings = Settings()
