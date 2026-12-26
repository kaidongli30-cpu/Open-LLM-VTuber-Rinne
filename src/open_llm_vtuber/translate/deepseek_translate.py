from typing import Optional

import requests
from loguru import logger

from ..memory.memory_llm_fallback import may_send_request
from ..usage_functions import record_model_call, text_chars
from .ollama_local_translate import OllamaLocalTranslate


class DeepSeekTranslate(OllamaLocalTranslate):
    """Use the local translation pipeline with DeepSeek as its transport."""

    LOG_NAME = "DeepSeek translation"

    def __init__(self, config: dict):
        super().__init__(config)
        self.api_url = config.get("api_url") or "https://api.deepseek.com/v1/chat/completions"
        self.api_key = config.get("api_key", "")
        self.proxy_url = config.get("proxy_url") or None
        self.model = config.get("model") or "deepseek-v4-pro"
        self.max_tokens = int(config.get("max_tokens", 512))

    @classmethod
    def _read_json_file(cls, raw_path: Optional[str]) -> dict[str, str]:
        try:
            return super()._read_json_file(raw_path)
        except (OSError, ValueError, TypeError) as exc:
            logger.warning(
                "DeepSeek translation glossary unavailable ({}); continuing without it",
                type(exc).__name__,
            )
            return {}

    def _request_messages(self, messages: list[dict[str, str]]) -> str:
        if not may_send_request(self.api_url, self.api_key):
            raise ValueError("翻译没有能用的钥匙，这次不翻译")
        kwargs = {
            "headers": {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            "json": {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "thinking": {"type": "disabled"},
            },
            "timeout": self.timeout_seconds,
        }
        if self.proxy_url:
            kwargs["proxies"] = {"http": self.proxy_url, "https": self.proxy_url}
        with requests.Session() as session:
            session.trust_env = False
            response = session.post(self.api_url, **kwargs)
            if response.status_code != 200:
                raise Exception(
                    f"DeepSeek translate error {response.status_code}: {response.text}"
                )
            data = response.json()
            record_model_call(
                self.api_url, self.model, usage=data.get("usage"),
                request_chars=text_chars(messages),
            )
            choices = data.get("choices") or []
            message = (choices[0].get("message") or {}) if choices else {}
            return str(message.get("content") or "").strip()
