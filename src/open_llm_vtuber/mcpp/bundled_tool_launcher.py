"""Run a bundled MCP entry point with only its own site-packages (-I -S)."""

import importlib
from pathlib import Path
import site
import sys


def main():
    packages, entry, *arguments = sys.argv[1:]
    site.addsitedir(str(Path(packages).resolve()))
    module_name, function_name = entry.split(":", 1)
    sys.argv = ["duckduckgo-mcp-server", *arguments]
    return getattr(importlib.import_module(module_name), function_name)()


if __name__ == "__main__":
    sys.exit(main())
