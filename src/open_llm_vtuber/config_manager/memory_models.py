"""Optional per-job model overrides for the four memory jobs (MON-134).

Each job may name its own OpenAI-compatible endpoint. An empty override keeps
that job's existing default path, so configurations without this section run
exactly as before.
"""

from typing import ClassVar, Dict

from pydantic import Field, model_validator

from .i18n import Description, I18nMixin


class MemoryModelOverrideConfig(I18nMixin):
    """One memory job's own endpoint. Empty base_url and model mean default."""

    base_url: str | None = Field("", alias="base_url")
    api_key: str | None = Field("", alias="api_key")
    model: str | None = Field("", alias="model")

    DESCRIPTIONS: ClassVar[Dict[str, Description]] = {
        "base_url": Description(
            en="Base URL of an OpenAI-compatible API; empty keeps the default.",
            zh="OpenAI 兼容接口的 Base URL；留空沿用原来的设置。",
        ),
        "api_key": Description(
            en="API key for this endpoint (local servers may leave it empty).",
            zh="这个接口的 API Key（本机服务可以不填）。",
        ),
        "model": Description(
            en="Model name; set together with base_url.",
            zh="模型名称；要和 base_url 一起填。",
        ),
    }

    @model_validator(mode="after")
    def _base_url_and_model_together(self):
        has_base_url = bool((self.base_url or "").strip())
        has_model = bool((self.model or "").strip())
        if has_base_url != has_model:
            raise ValueError("memory model override needs both base_url and model")
        return self


class MemoryModelsConfig(I18nMixin):
    """Overrides for the diary, its compaction, Layer 2 and daily events."""

    diary: MemoryModelOverrideConfig = Field(
        default_factory=MemoryModelOverrideConfig, alias="diary"
    )
    compaction: MemoryModelOverrideConfig = Field(
        default_factory=MemoryModelOverrideConfig, alias="compaction"
    )
    layer2: MemoryModelOverrideConfig = Field(
        default_factory=MemoryModelOverrideConfig, alias="layer2"
    )
    events: MemoryModelOverrideConfig = Field(
        default_factory=MemoryModelOverrideConfig, alias="events"
    )

    DESCRIPTIONS: ClassVar[Dict[str, Description]] = {
        "diary": Description(en="Model for writing the diary", zh="写日记用的模型"),
        "compaction": Description(
            en="Model for compacting the latest diary", zh="日记压缩用的模型"
        ),
        "layer2": Description(
            en="Model for updating the personal background", zh="个人背景用的模型"
        ),
        "events": Description(en="Model for daily events", zh="每日事件用的模型"),
    }
