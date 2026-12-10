"""Defaults shared by the unattended worker and read-only tools."""

from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field, field_validator


class MediaNamingConfig(BaseModel):
    version: Literal["v56", "v57"] = "v57"
    enabled: bool = True
    provider: Literal["local"] = "local"
    model: str = "qwen3.5:4b-q4_K_M"
    api_url: str = "http://127.0.0.1:11434/api/chat"
    minimum_age_seconds: float = Field(default=7200, ge=0)
    poll_seconds: float = Field(default=60, gt=0)
    conversation_quiet_seconds: float = Field(default=600, ge=0)
    maximum_attempts: int = Field(default=3, ge=1, le=3)

    @field_validator("api_url")
    @classmethod
    def local_only(cls, value: str) -> str:
        parsed = urlparse(value)
        if parsed.scheme != "http" or parsed.hostname not in {
            "127.0.0.1",
            "localhost",
            "::1",
        }:
            raise ValueError("media naming requires local Ollama")
        return value
