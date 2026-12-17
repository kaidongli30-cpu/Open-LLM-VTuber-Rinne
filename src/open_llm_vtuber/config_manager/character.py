# config_manager/character.py
from pydantic import Field, field_validator
from typing import Dict, ClassVar, Literal
from ..reply_language import configured_reply_language
from .i18n import I18nMixin, Description
from .asr import ASRConfig
from .tts import TTSConfig
from .vad import VADConfig
from .tts_preprocessor import TTSPreprocessorConfig
from .daily_child_event import DailyChildEventGenerationConfig
from .layer2_memory import Layer2MemoryGenerationConfig
from .memory_models import MemoryModelsConfig
from .today_summary import TodaySummaryConfig

from .agent import AgentConfig


class DiaryGenerationConfig(I18nMixin):
    """Select the writer used to produce the manually approved diary draft."""

    pipeline: Literal["legacy", "deepseek_three_step"] = "legacy"

    DESCRIPTIONS: ClassVar[Dict[str, Description]] = {
        "pipeline": Description(
            en="Diary draft pipeline (approval is required in both modes)",
            zh="日记初稿流程（两种模式都需要批准）",
        ),
    }


class CharacterConfig(I18nMixin):
    """Character configuration settings."""

    conf_name: str = Field(..., alias="conf_name")
    conf_uid: str = Field(..., alias="conf_uid")
    live2d_model_name: str = Field(..., alias="live2d_model_name")
    character_name: str = Field(default="", alias="character_name")
    human_name: str = Field(default="Human", alias="human_name")
    avatar: str = Field(default="", alias="avatar")
    persona_prompt: str = Field(..., alias="persona_prompt")
    reply_language: Literal["zh", "en", "ja"] = Field(
        default="zh", alias="reply_language"
    )

    @field_validator("reply_language", mode="before")
    @classmethod
    def normalize_language(cls, value: object) -> str:
        return configured_reply_language(value)

    diary_generation: DiaryGenerationConfig = Field(
        default_factory=DiaryGenerationConfig
    )
    daily_child_event_generation: DailyChildEventGenerationConfig = Field(
        default_factory=DailyChildEventGenerationConfig,
        alias="daily_child_event_generation",
    )
    layer2_memory_generation: Layer2MemoryGenerationConfig = Field(
        default_factory=Layer2MemoryGenerationConfig,
        alias="layer2_memory_generation",
    )
    memory_models: MemoryModelsConfig = Field(
        default_factory=MemoryModelsConfig,
        alias="memory_models",
    )
    agent_config: AgentConfig = Field(..., alias="agent_config")
    today_summary: TodaySummaryConfig = Field(default_factory=TodaySummaryConfig)
    asr_config: ASRConfig = Field(..., alias="asr_config")
    tts_config: TTSConfig = Field(..., alias="tts_config")
    vad_config: VADConfig = Field(..., alias="vad_config")
    tts_preprocessor_config: TTSPreprocessorConfig = Field(
        ..., alias="tts_preprocessor_config"
    )

    DESCRIPTIONS: ClassVar[Dict[str, Description]] = {
        "conf_name": Description(
            en="Name of the character configuration", zh="角色配置名称"
        ),
        "conf_uid": Description(
            en="Unique identifier for the character configuration",
            zh="角色配置唯一标识符",
        ),
        "live2d_model_name": Description(
            en="Name of the Live2D model to use", zh="使用的Live2D模型名称"
        ),
        "character_name": Description(
            en="Name of the AI character in conversation", zh="对话中AI角色的名字"
        ),
        "persona_prompt": Description(
            en="Persona prompt. The persona of your character.", zh="角色人设提示词"
        ),
        "reply_language": Description(
            en="Language of the character's replies and subtitles: zh, en or ja (the voice stays Japanese)",
            zh="角色回复和字幕的语言：zh、en 或 ja（语音始终是日语）",
        ),
        "diary_generation": Description(
            en="Diary draft generation settings", zh="日记初稿生成设置"
        ),
        "daily_child_event_generation": Description(
            en="Independent diary-to-child-event model configuration",
            zh="独立的日记到子事件模型配置",
        ),
        "layer2_memory_generation": Description(
            en="Daily Layer-2 user-background update and injection settings",
            zh="每日第二层用户背景更新与注入配置",
        ),
        "memory_models": Description(
            en="Optional own models for the diary, compaction, Layer 2 and events",
            zh="日记、日记压缩、个人背景、每日事件各自可选的模型",
        ),
        "agent_config": Description(
            en="Configuration for the conversation agent", zh="对话代理配置"
        ),
        "today_summary": Description(
            en="Independent today's life summary and diary reuse",
            zh="独立的今日生活摘要保存与日记复用",
        ),
        "asr_config": Description(
            en="Configuration for Automatic Speech Recognition", zh="语音识别配置"
        ),
        "tts_config": Description(
            en="Configuration for Text-to-Speech", zh="语音合成配置"
        ),
        "vad_config": Description(
            en="Configuration for Voice Activity Detection", zh="语音活动检测配置"
        ),
        "tts_preprocessor_config": Description(
            en="Configuration for Text-to-Speech Preprocessor",
            zh="语音合成预处理器配置",
        ),
        "human_name": Description(
            en="Name of the human user in conversation", zh="对话中人类用户的名字"
        ),
        "avatar": Description(
            en="Avatar image path for the character", zh="角色头像图片路径"
        ),
    }

    @field_validator("persona_prompt")
    def check_default_persona_prompt(cls, v):
        if not v:
            raise ValueError(
                "Persona_prompt cannot be empty. Please provide a persona prompt."
            )
        return v

    @field_validator("character_name")
    def set_default_character_name(cls, v, values):
        if not v and "conf_name" in values:
            return values["conf_name"]
        return v
