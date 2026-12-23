# config_manager/utils.py
import yaml
from collections.abc import Mapping
from pathlib import Path
from typing import Union, Dict, Any, TypeVar
from pydantic import BaseModel, ValidationError
import os
import re
import chardet
from copy import deepcopy
from loguru import logger

from .main import Config
from ..background_catalog import load_background_catalog
from ..data_paths import config_path

T = TypeVar("T", bound=BaseModel)
_ENV_REFERENCE = re.compile(r"\$\{(\w+)\}")
_MEDIA_CONNECTION_PATH = ("character_config", "agent_config", "media_analysis")
_MEDIA_CONNECTION_FIELDS = {"base_url", "api_key", "api_key_file", "model"}


def expand_config_environment(text: str, environment: Mapping[str, str]) -> str:
    """Substitute each reference in the original text exactly once."""
    return _ENV_REFERENCE.sub(lambda match: environment.get(match[1], match[0]), text)


def _expand_yaml_environment(content: str) -> str:
    if not _ENV_REFERENCE.search(content):
        return content

    # Mask references for parsing only. The source offsets let us preserve the
    # media connection fields, including values supplied through YAML aliases.
    masked = _ENV_REFERENCE.sub(lambda match: "x" * len(match[0]), content)
    root = yaml.compose(masked, Loader=yaml.SafeLoader)
    spans = set()
    visited = set()

    def protect(node, path):
        if (node, path) in visited:
            return
        visited.add((node, path))
        if isinstance(node, yaml.MappingNode):
            for key, value in node.value:
                if key.tag == "tag:yaml.org,2002:merge":
                    protect(value, path)
                elif path and key.value == path[0]:
                    protect(value, path[1:])
                elif not path and key.value in _MEDIA_CONNECTION_FIELDS:
                    spans.add((value.start_mark.index, value.end_mark.index))
        elif isinstance(node, yaml.SequenceNode):
            for item in node.value:
                protect(item, path)
        elif isinstance(node, yaml.ScalarNode):
            spans.add((node.start_mark.index, node.end_mark.index))

    protect(root, _MEDIA_CONNECTION_PATH)
    return _ENV_REFERENCE.sub(
        lambda m: m[0] if any(start <= m.start() < end for start, end in spans)
        else os.getenv(m[1], m[0]),
        content,
    )


def _merge_config(base: dict, local: dict) -> dict:
    merged = deepcopy(base)
    for key, value in local.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_config(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def read_yaml(config_path: str) -> Dict[str, Any]:
    """
    Read the specified YAML configuration file with environment variable substitution
    and guess encoding. Return the configuration data as a dictionary.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Configuration data as a dictionary.

    Raises:
        FileNotFoundError: If the configuration file is not found.
        IOError: If the configuration file cannot be read.
        ConfigSyntaxError: If the file is not valid YAML.
    """

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    content = load_text_file_with_guess_encoding(config_path)
    if not content:
        raise IOError(f"Failed to read configuration file: {config_path}")

    try:
        config = yaml.safe_load(_expand_yaml_environment(content))
        # The published conf.yaml stays unchanged. Each installation may keep
        # credentials and personal settings in a Git-ignored local overlay.
        local_path = Path(config_path).with_name("conf.local.yaml")
        if Path(config_path).name.lower() == "conf.yaml" and local_path.is_file():
            if not isinstance(config, dict):
                raise ValueError("conf.yaml must contain a YAML mapping")
            local_content = load_text_file_with_guess_encoding(str(local_path))
            if local_content is None:
                raise IOError(f"Failed to read configuration file: {local_path}")
            local_config = yaml.safe_load(_expand_yaml_environment(local_content))
            if not isinstance(local_config, dict):
                raise ValueError("conf.local.yaml must contain a YAML mapping")
            return _merge_config(config, local_config)
        return config
    except yaml.YAMLError as e:
        logger.critical("Error parsing YAML file: {}", type(e).__name__)
        # The parser's own message quotes the broken line, so it goes no further:
        # whoever catches this can log it whole.
        mark = getattr(e, "problem_mark", None)
        raise ConfigSyntaxError(mark.line + 1 if mark else None) from None


class ConfigSyntaxError(yaml.YAMLError):
    """A YAML file that cannot be parsed. It names the line only: the file can hold keys."""

    def __init__(self, line: int | None) -> None:
        super().__init__(f"invalid YAML near line {line}" if line else "invalid YAML")
        self.line = line


def validate_config(config_data: dict) -> Config:
    """
    Validate configuration data against the Config model.

    Args:
        config_data: Configuration data to validate.

    Returns:
        Validated Config object.

    Raises:
        ValidationError: If the configuration fails validation.
    """
    try:
        return Config(**config_data)
    except ValidationError as e:
        logger.critical(
            "Error validating configuration: error_count={}", e.error_count()
        )
        raise e


def error_text(error: BaseException) -> str:
    """str(error), except for refused settings: those are named, never quoted.

    Pydantic quotes what it refused, and a setting's value can be an access key.
    """
    if not isinstance(error, ValidationError):
        return str(error)
    return "; ".join(
        f"{'.'.join(map(str, entry['loc'])) or 'settings'}: {entry['type']}"
        for entry in error.errors()
    )


def load_text_file_with_guess_encoding(file_path: str) -> str | None:
    """
    Load a text file with guessed encoding.

    Parameters:
    - file_path (str): The path to the text file.

    Returns:
    - str: The content of the text file or None if an error occurred.
    """
    encodings = ["utf-8", "utf-8-sig", "gbk", "gb2312", "ascii", "cp936"]

    for encoding in encodings:
        try:
            with open(file_path, "r", encoding=encoding) as file:
                return file.read()
        except UnicodeDecodeError:
            continue
    # If common encodings fail, try chardet to guess the encoding
    try:
        with open(file_path, "rb") as file:
            raw_data = file.read()
        detected = chardet.detect(raw_data)
        if detected["encoding"]:
            return raw_data.decode(detected["encoding"])
    except Exception as e:
        logger.error(f"Error detecting encoding for config file {file_path}: {e}")
    return None


def save_config(config: BaseModel, config_path: Union[str, Path]):
    """
    Saves a Pydantic model to a YAML configuration file.

    Args:
        config: The Pydantic model to save.
        config_path: Path to the YAML configuration file.
    """
    config_file = Path(config_path)
    config_data = config.model_dump(
        by_alias=True, exclude_unset=True, exclude_none=True
    )

    try:
        with open(config_file, "w", encoding="utf-8") as f:
            yaml.dump(config_data, f, allow_unicode=True)
    except yaml.YAMLError as e:
        raise yaml.YAMLError(f"Error writing YAML file: {e}")


def scan_config_alts_directory(config_alts_dir: str) -> list[dict]:
    """
    Scan the config_alts directory and return a list of config information.
    Each config info contains the filename and its display name from the config.

    Parameters:
    - config_alts_dir (str): The path to the config_alts directory.

    Returns:
    - list[dict]: A list of dicts containing config info:
        - filename: The actual config file name
        - name: Display name from config, falls back to filename if not specified
    """
    config_files = []

    # Add default config first
    default_config = read_yaml(str(config_path()))
    config_files.append(
        {
            "filename": "conf.yaml",
            "name": default_config.get("character_config", {}).get(
                "conf_name", "conf.yaml"
            )
            if default_config
            else "conf.yaml",
        }
    )

    # Scan other configs
    for root, _, files in os.walk(config_alts_dir):
        for file in files:
            if file.endswith(".yaml"):
                config: dict = read_yaml(os.path.join(root, file))
                config_files.append(
                    {
                        "filename": file,
                        "name": config.get("character_config", {}).get(
                            "conf_name", file
                        )
                        if config
                        else file,
                    }
                )
    logger.debug(f"Found config files: {config_files}")
    return config_files


def scan_bg_directory() -> list[str]:
    bg_files = []
    bg_dir = "backgrounds"
    catalog = load_background_catalog(bg_dir)
    listed = list(catalog.files) if catalog is not None else []
    # A catalog orders the bundled scenes; images users add stay selectable.
    hidden = {*listed, *catalog.aliases} if catalog is not None else set()
    for root, _, files in os.walk(bg_dir):
        for file in files:
            if file.endswith((".jpg", ".jpeg", ".png", ".gif")) and file not in hidden:
                bg_files.append(file)
    return listed + bg_files
