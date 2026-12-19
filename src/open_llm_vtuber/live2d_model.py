import json
import re
import chardet
from loguru import logger


_BRACKET_TAG = re.compile(r"\[([A-Za-z][A-Za-z0-9 _-]*)\]")
_FULLWIDTH_BRACKET_TAG = re.compile(
    r"(?:【([A-Za-z][A-Za-z0-9 _-]*)】|［([A-Za-z][A-Za-z0-9 _-]*)］)"
)


def normalize_known_emotion_tags(target_str: str, emo_map) -> str:
    """Convert fullwidth ``【name】`` / ``［name］`` tags to ``[name]`` for known emotions.

    Unknown ``【...】`` / ``［...］`` prose or headings are left untouched.
    """
    if not isinstance(target_str, str) or not target_str or not emo_map:
        return target_str
    valid_tags = {str(key).casefold() for key in emo_map}

    def replace(match: re.Match[str]) -> str:
        label = match.group(1) if match.group(1) is not None else match.group(2)
        return f"[{label}]" if label.casefold() in valid_tags else match.group(0)

    return _FULLWIDTH_BRACKET_TAG.sub(replace, target_str)


_STICKER_TAG = re.compile(r"\[表情包:[^\]\r\n]*\]")
_QQ_PROTECTED_TAG = re.compile(f"{_STICKER_TAG.pattern}|{_BRACKET_TAG.pattern}")


def sanitize_preserving_qq_stickers(text, sanitizer):
    """QQ keeps raw sticker markers for its private delivery boundary."""
    from uuid import uuid4

    protected = {}
    names = None

    def protect(match):
        nonlocal names
        shorthand = match.group(1)
        if shorthand is not None:
            if names is None:
                from integrations.astrbot_plugin_rinne_private.companion_store import CompanionStore
                from .agent_runtime.text_turn import private_qq_companion_root

                names = {row["name"] for row in CompanionStore(private_qq_companion_root()).available()}
            if shorthand not in names:
                return match.group(0)
        token = 'RinneSticker' + uuid4().hex
        protected[token] = match.group(0)
        return token

    result = sanitizer(_QQ_PROTECTED_TAG.sub(protect, text))
    for token, marker in protected.items():
        result = result.replace(token, marker)
    return result

# This class will only prepare the payload for the live2d model
# the process of sending the payload should be done by the caller
# This class is **Not responsible** for sending the payload to the server


class Live2dModel:
    """
    A class to represent a Live2D model. This class only prepares and stores the information of the Live2D model. It does not send anything to the frontend or server or anything.

    Attributes:
        model_dict_path (str): The path to the model dictionary file.
        live2d_model_name (str): The name of the Live2D model.
        model_info (dict): The information of the Live2D model.
        emo_map (dict): The emotion map of the Live2D model.
        emo_str (str): The string representation of the emotion map of the Live2D model.
    """

    model_dict_path: str
    live2d_model_name: str
    model_info: dict
    emo_map: dict
    emo_str: str

    def __init__(
        self,
        live2d_model_name: str,
        model_dict_path: str = "model_dict.json",
        emotion_map_override: dict[str, int] | None = None,
    ):
        self.model_dict_path: str = model_dict_path
        self.live2d_model_name: str = live2d_model_name
        self.emotion_map_override = emotion_map_override
        self.set_model(live2d_model_name)

    def set_model(self, model_name: str) -> None:
        """
        Set the model with its name and load the model information. This method will initialize the `self.model_info`, `self.emo_map`, and `self.emo_str` attributes.
        This method is called in the constructor.

        Parameters:
            model_name (str): The name of the live2d model.

            Returns:
            None
        """

        self.model_info: dict = self._lookup_model_info(model_name)
        source_map = self.emotion_map_override or self.model_info["emotionMap"]
        self.emo_map: dict = {k.lower(): v for k, v in source_map.items()}
        self.emo_str: str = " ".join([f"[{key}]," for key in self.emo_map.keys()])
        # emo_str is a string of the keys in the emoMap dictionary. The keys are enclosed in square brackets.
        # example: `"[fear], [anger], [disgust], [sadness], [joy], [neutral], [surprise]"`

    def _load_file_content(self, file_path: str) -> str:
        """Load the content of a file with robust encoding handling."""
        # Try common encodings first
        encodings = ["utf-8", "utf-8-sig", "gbk", "gb2312", "ascii"]

        for encoding in encodings:
            try:
                with open(file_path, "r", encoding=encoding) as file:
                    return file.read()
            except UnicodeDecodeError:
                continue

        # If all common encodings fail, try to detect encoding
        try:
            with open(file_path, "rb") as file:
                raw_data = file.read()
            detected = chardet.detect(raw_data)
            detected_encoding = detected["encoding"]

            if detected_encoding:
                try:
                    return raw_data.decode(detected_encoding)
                except UnicodeDecodeError:
                    pass
        except Exception as e:
            logger.error(f"Error detecting encoding for {file_path}: {e}")

        raise UnicodeError(f"Failed to decode {file_path} with any encoding")

    def _lookup_model_info(self, model_name: str) -> dict:
        """
        Find the model information from the model dictionary and return the information about the matched model.

        Parameters:
            model_name (str): The name of the live2d model.

        Returns:
            dict: The dictionary with the information of the matched model.

        Raises:
            FileNotFoundError if the model dictionary file is not found.

            json.JSONDecodeError if the model dictionary file is not a valid JSON file.

            KeyError if the model name is not found in the model dictionary.

        """

        self.live2d_model_name = model_name

        try:
            file_content = self._load_file_content(self.model_dict_path)
            model_dict = json.loads(file_content)
        except FileNotFoundError as file_e:
            logger.critical(
                f"Model dictionary file not found at {self.model_dict_path}."
            )
            raise file_e
        except json.JSONDecodeError as json_e:
            logger.critical(
                f"Error decoding JSON from model dictionary file at {self.model_dict_path}."
            )
            raise json_e
        except UnicodeError as uni_e:
            logger.critical(
                f"Error reading model dictionary file at {self.model_dict_path}."
            )
            raise uni_e
        except Exception as e:
            logger.critical(
                f"Error occurred while reading model dictionary file at {self.model_dict_path}."
            )
            raise e

        # Find the model in the model_dict
        matched_model = next(
            (model for model in model_dict if model["name"] == model_name), None
        )

        if matched_model is None:
            logger.critical(f"Unable to find {model_name} in {self.model_dict_path}.")
            raise KeyError(
                f"{model_name} not found in model dictionary {self.model_dict_path}."
            )

        # The feature: "translate model url to full url if it starts with '/' " is no longer implemented here

        logger.info("Model Information Loaded.")

        return matched_model

    def normalize_known_emotion_tags(self, target_str: str) -> str:
        """Convert known fullwidth emotion tags to ASCII ``[name]`` form."""
        return normalize_known_emotion_tags(target_str, getattr(self, "emo_map", None))

    def extract_emotion(self, str_to_check: str) -> list:
        """
        Check the input string for any emotion keywords and return a list of values (the expression index) of the emotions found in the string.

        Parameters:
            str_to_check (str): The string to check for emotions.

        Returns:
            list: A list of values of the emotions found in the string. An empty list is returned if no emotions are found.
        """

        expression_list = []
        str_to_check = self.normalize_known_emotion_tags(str_to_check).lower()

        i = 0
        while i < len(str_to_check):
            if str_to_check[i] != "[":
                i += 1
                continue
            for key in self.emo_map.keys():
                emo_tag = f"[{key}]"
                if str_to_check[i : i + len(emo_tag)] == emo_tag:
                    expression_list.append(self.emo_map[key])
                    i += len(emo_tag) - 1
                    break
            i += 1
        return expression_list

    def remove_emotion_keywords(self, target_str: str) -> str:
        """
        Remove the emotion keywords from the input string and return the cleaned string.

        Parameters:
            str_to_check (str): The string to check for emotions.

        Returns:
            str: The cleaned string with the emotion keywords removed.
        """

        target_str = self.normalize_known_emotion_tags(target_str)
        lower_str = target_str.lower()

        for key in self.emo_map.keys():
            lower_key = f"[{key}]".lower()
            while lower_key in lower_str:
                start_index = lower_str.find(lower_key)
                end_index = start_index + len(lower_key)
                target_str = target_str[:start_index] + target_str[end_index:]
                lower_str = lower_str[:start_index] + lower_str[end_index:]
        return target_str

    def remove_unknown_emotion_tags(self, target_str: str) -> str:
        """Remove model-invented bracket tags while preserving valid emotions.

        Emotion tags are a renderer contract, not part of the character's
        spoken text.  Providers sometimes invent labels such as
        ``[curious]`` or ``[suddenly remembering]``.  Those labels must not
        leak into the UI, QQ text, or persisted assistant history.  Only the
        ASCII bracket-tag form is considered here so ordinary bracketed prose
        and citations remain untouched.
        """

        if not isinstance(target_str, str) or not target_str:
            return target_str
        target_str = self.normalize_known_emotion_tags(target_str)
        target_str = _STICKER_TAG.sub("", target_str)
        valid_tags = {str(key).casefold() for key in self.emo_map}

        def replace(match: re.Match[str]) -> str:
            return match.group(0) if match.group(1).casefold() in valid_tags else ""

        return _BRACKET_TAG.sub(replace, target_str).strip()
