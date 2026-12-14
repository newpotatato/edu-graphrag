"""Agent settings: which LLM to call and where the pipeline's signals live."""

from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class AgentSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AGENT_", env_file=".env", extra="ignore", populate_by_name=True
    )

    # offline: deterministic keyword planner, no LLM calls (tests, a demo without a key).
    # openai: any OpenAI-compatible Chat Completions API with tool calling - OpenAI,
    # OpenRouter, vLLM, LM Studio, Ollama (`http://host.docker.internal:11434/v1`).
    llm: Literal["openai", "offline"] = "offline"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = "gpt-4o-mini"
    llm_timeout: float = Field(default=60.0, gt=0)

    # single: one agent with every tool; multi: a router hands the request to the analyst
    # (read-only tools) or to the operator (tools that change the system).
    mode: Literal["single", "multi"] = "single"
    # Model <-> tools round trips per question; bounds cost and runaway loops.
    max_steps: int = Field(default=6, ge=1, le=20)
    # Upper bound of one tool result passed back to the model, characters (token budget).
    tool_result_chars: int = Field(default=6000, ge=500)

    api_url: str = "http://app:8000"
    prometheus_url: str = "http://prometheus:9090"
    loki_url: str = "http://loki:3100"
    tempo_url: str = "http://tempo:3200"
    http_timeout: float = Field(default=10.0, gt=0)

    # Shared with the other services, hence no AGENT_ prefix.
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="INFO", validation_alias="LOG_LEVEL"
    )
    log_json: bool = Field(default=True, validation_alias="LOG_JSON")
