"""MCP Server Manager for Open-LLM-Vtuber."""

import shutil
import json
import os
import re
import sys

from pathlib import Path
from typing import Dict, Optional, Union, Any
from loguru import logger

from .types import MCPServer
from .server_names import (
    SEARCH_SERVER_NAME,
    SEARCH_SERVER_ALIASES,
    canonical_server_name,
    normalize_server_names,
)
from .utils.path import validate_file

DEFAULT_CONFIG_PATH = "mcp_servers.json"
_ENV_REFERENCE_RE = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")


def _resolve_explicit_environment(
    configured: dict[str, str] | None,
) -> dict[str, str] | None:
    """Resolve only whole-value ${NAME} references from the parent process."""

    resolved: dict[str, str] = {
        key: os.environ[key] for key in ("RINNE_DATA_ROOT", "RINNE_RUNTIME_ROOT")
        if os.environ.get(key)
    }
    if "RINNE_RUNTIME_ROOT" in resolved:
        resolved["PYTHONNOUSERSITE"] = "1"
    if configured is None and not resolved:
        return None
    for key, value in (configured or {}).items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError("MCP server environment keys and values must be strings")
        match = _ENV_REFERENCE_RE.fullmatch(value)
        resolved[key] = os.environ.get(match.group(1), "") if match else value
    return resolved


class ServerRegistry:
    """MCP Server Manager for managing server files."""

    def __init__(self, config_path: str | Path = DEFAULT_CONFIG_PATH) -> None:
        """Initialize the MCP Server Manager."""
        try:
            config_path = validate_file(config_path, ".json")
        except ValueError:
            logger.error(
                f"MCPSR: File '{config_path}' does not exist, or is not a json file."
            )
            raise ValueError(
                f"MCPSR: File '{config_path}' does not exist, or is not a json file."
            )

        self.config: Dict[str, Union[str, dict]] = json.loads(
            config_path.read_text(encoding="utf-8")
        )

        self.servers: Dict[str, MCPServer] = {}

        self.npx_available = self._detect_runtime("npx")
        self.uvx_available = self._detect_runtime("uvx")
        self.node_available = self._detect_runtime("node")

        self.load_servers()

    def _detect_runtime(self, target: str) -> bool:
        """Check if a runtime is available in the system PATH."""
        founded = shutil.which(target)
        return True if founded else False

    def load_servers(self) -> None:
        """Load servers from the config file."""
        servers_config: Dict[str, Dict[str, Any]] = self.config.get("mcp_servers", {})
        if servers_config == {}:
            logger.warning("MCPSR: No servers found in the config file.")
            return

        for server_name, server_details in servers_config.items():
            canonical = canonical_server_name(server_name)
            if canonical != server_name:
                logger.info("MCP 旧名已换成新名：{} -> {}", server_name, canonical)
                if canonical in servers_config:
                    continue
            server_name = canonical
            if "command" not in server_details or "args" not in server_details:
                logger.warning(
                    f"MCPSR: Invalid server details for '{server_name}'. Ignoring."
                )
                continue

            command = server_details["command"]
            match = _ENV_REFERENCE_RE.fullmatch(command)
            if match:
                name = match.group(1)
                command = os.environ.get(name, sys.executable if name == "RINNE_BACKEND_PYTHON" else "")
            args = server_details["args"]
            if command == "npx":
                if not self.npx_available:
                    logger.warning(
                        f"MCPSR: npx is not available. Cannot load server '{server_name}'."
                    )
                    continue
            elif command == "uvx":
                # MON-265: the packaged search tool comes first. A system uvx can
                # pick a Python on this PC that the search tool cannot run on.
                bundled = self._bundled_search(args)
                if bundled is not None:
                    command, args = bundled
                    logger.info(
                        "MCPSR: '{}' 使用安装包自带的搜索工具：{}", server_name, command
                    )
                elif not self.uvx_available:
                    logger.warning(
                        f"MCPSR: uvx is not available. Cannot load server '{server_name}'."
                    )
                    continue

            elif command == "node":
                if not self.node_available:
                    logger.warning(
                        f"MCPSR: node is not available. Cannot load server '{server_name}'."
                    )
                    continue

            self.servers[server_name] = MCPServer(
                name=server_name,
                command=command,
                args=args,
                env=_resolve_explicit_environment(server_details.get("env", None)),
                cwd=server_details.get("cwd", None),
                timeout=server_details.get("timeout", None),
            )
            logger.debug(f"MCPSR: Loaded server: '{server_name}'.")

    def _bundled_search(self, args):
        runtime = os.environ.get("RINNE_RUNTIME_ROOT", "").strip()
        if not runtime or not args or args[0].split("==", 1)[0].lower().replace("_", "-") != "duckduckgo-mcp-server":
            return None
        root = Path(runtime) / "tools" / "deepseek-search"
        executable = root / "python" / "python.exe"
        packages = root / "site-packages"
        missing = [p for p in (executable, packages) if not (p.is_file() if p == executable else p.is_dir())]
        if missing:
            logger.warning("MCPSR: 搜索工具缺件：{}", "; ".join(map(str, missing)))
            return None
        launcher = Path(__file__).with_name("bundled_tool_launcher.py").resolve()
        return str(executable), ["-I", "-S", str(launcher), str(packages), "duckduckgo_mcp_server.server:main", *args[1:]]

    def remove_server(self, server_name: str) -> None:
        """Remove a server from the available servers."""
        server_name = self.resolve_server_name(server_name)
        try:
            self.servers.pop(server_name)
            logger.info(f"MCPSR: Removed server: {server_name}")
        except KeyError:
            logger.warning(f"MCPSR: Server '{server_name}' not found. Cannot remove.")

    def get_server(self, server_name: str) -> Optional[MCPServer]:
        """Get the server by name."""
        server_name = self.resolve_server_name(server_name)
        return self.servers.get(server_name, None)

    def resolve_server_name(self, server_name: str) -> str:
        canonical = canonical_server_name(server_name)
        if canonical in self.servers:
            return canonical
        if canonical == SEARCH_SERVER_NAME:
            for alias in SEARCH_SERVER_ALIASES:
                if alias in self.servers:
                    return alias
        return canonical

    def enabled_server_names(self, names):
        return list(dict.fromkeys(
            self.resolve_server_name(name) for name in normalize_server_names(names)
        ))
