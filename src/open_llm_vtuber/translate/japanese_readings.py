"""Apply pronunciation readings only to the text sent to speech synthesis."""

import re

from .ollama_local_translate import OllamaLocalTranslate
from .translate_interface import TranslateInterface


DEFAULT_GLOSSARY = "assets/rinne-voice-v2/translation-glossary.json"


class JapaneseReadings(TranslateInterface):
    def __init__(self, translator=None, config=None):
        self.translator = translator
        config = config or {}
        try:
            readings = OllamaLocalTranslate._read_json_file(DEFAULT_GLOSSARY)
        except FileNotFoundError:
            readings = {}
        readings = {
            "凛祢": "りんね", "凛緒": "りお", "凛绪": "りお",
            "園神凛祢": "そのがみりんね", "園神凛緒": "そのがみりお",
            "十香": "とおか", "狂三": "くるみ",
            **readings,
            **getattr(translator, "glossary", {}),
        }
        if config.get("glossary") is not None:
            readings.update(config["glossary"])
        elif config.get("glossary_path") and config["glossary_path"] != DEFAULT_GLOSSARY:
            readings.update(OllamaLocalTranslate._read_json_file(config["glossary_path"]))
        for source, reading in list(readings.items()):
            if "凛" in source:
                readings.setdefault(source.replace("凛", "凜"), reading)
            if "祢" in source:
                readings.setdefault(source.replace("祢", "禰"), reading)
        self.readings = {str(source): str(reading) for source, reading in readings.items() if source and reading}
        self.pattern = re.compile("|".join(map(re.escape, sorted(self.readings, key=len, reverse=True))))

    def translate(self, text: str) -> str:
        japanese = self.translator.translate(text) if self.translator else text
        return self.pattern.sub(lambda match: self.readings[match[0]], japanese)
