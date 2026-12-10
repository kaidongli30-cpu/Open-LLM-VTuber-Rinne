"""Initialize private runtime folders from an explicitly supplied public template.

Run with ``python -m open_llm_vtuber.data_root init --data-root ... --template ...``.
An optional DeepSeek key is read only from the first line of standard input.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import sys
from typing import TextIO
import warnings


DATA_DIRECTORIES = (
    "cache",
    "logs",
    "temp",
    "conf_backups",
    "chat_history/rinne_01",
    "chat_history/rinne_01/events/child_events",
    "rinne_library/rinne_01/documents/待整理",
    "rinne_library/rinne_01/images/待整理",
    "rinne_library/rinne_01/videos/待整理",
)
DEEPSEEK_KEY_PATH = (
    "character_config",
    "agent_config",
    "llm_configs",
    "deepseek_llm",
    "llm_api_key",
)


class InitializationError(Exception):
    """Carry only a fixed, public error category across the CLI boundary."""


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse's usual message echoes untrusted arguments and filenames.
        raise InitializationError("argument_error") from None


def initialize_data_root(
    data_root: str | Path,
    template: str | Path,
    stdin: TextIO,
    *,
    program_root: str | Path | None = None,
) -> None:
    """Create missing directories and a config; never rewrite an existing file."""
    from .data_paths import configured_data_root

    try:
        root = configured_data_root({"RINNE_DATA_ROOT": str(data_root)})
        if root is None:
            raise ValueError
    except Exception:
        raise InitializationError("data_root_error") from None

    config = root / "conf.yaml"
    content = None
    # lexists also protects dangling symlinks: they are existing entries, too.
    if not os.path.lexists(config):
        try:
            content = Path(template).read_bytes()
        except Exception:
            raise InitializationError("template_error") from None
        try:
            key = stdin.readline().strip()
        except Exception:
            raise InitializationError("input_error") from None
        if key:
            try:
                # This is the same comment-preserving splice used by settings_api.
                # Keep parser diagnostics (which can contain YAML values) private.
                with (
                    redirect_stdout(io.StringIO()),
                    redirect_stderr(io.StringIO()),
                    warnings.catch_warnings(),
                ):
                    warnings.simplefilter("ignore")
                    from .settings_yaml import replace_value

                    content = replace_value(
                        content.decode("utf-8"),
                        DEEPSEEK_KEY_PATH,
                        key,
                        create_parents=True,
                    ).encode("utf-8")
            except Exception:
                raise InitializationError("config_error") from None

    try:
        root.mkdir(parents=True, exist_ok=True)
        for relative in DATA_DIRECTORIES:
            directory = root / relative
            # Do not initialize through existing symlinks/junctions into other data.
            if directory.resolve(strict=False) != directory:
                raise InitializationError("filesystem_error")
            directory.mkdir(parents=True, exist_ok=True)
        terminology = root / "asr_terminology.json"
        if not os.path.lexists(terminology):
            source = (
                Path.cwd() if program_root is None else Path(program_root)
            ) / "asr_terminology.json"
            if source.is_file():
                try:
                    with terminology.open("xb") as stream:
                        stream.write(source.read_bytes())
                except FileExistsError:
                    pass
        if content is not None:
            try:
                # Exclusive creation also protects a config created concurrently.
                with config.open("xb") as stream:
                    stream.write(content)
            except FileExistsError:
                pass
    except InitializationError:
        raise
    except Exception:
        raise InitializationError("filesystem_error") from None


def main(argv: list[str] | None = None) -> int:
    """Print fixed status categories only, never exception details or input."""
    try:
        parser = _Parser(prog="python -m open_llm_vtuber.data_root")
        commands = parser.add_subparsers(dest="command", required=True)
        init = commands.add_parser("init", help="initialize a private data root")
        init.add_argument("--data-root", required=True)
        init.add_argument("--template", required=True)
        init.add_argument("--program-root")
        args = parser.parse_args(argv)
        initialize_data_root(
            args.data_root, args.template, sys.stdin, program_root=args.program_root
        )
        print("initialized")
        return 0
    except InitializationError as error:
        # Only our fixed categories may cross this boundary.
        category = str(error)
        if category not in {
            "argument_error",
            "data_root_error",
            "template_error",
            "input_error",
            "config_error",
            "filesystem_error",
        }:
            category = "initialization_error"
        print(category, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 1
    except Exception:
        print("initialization_error", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
