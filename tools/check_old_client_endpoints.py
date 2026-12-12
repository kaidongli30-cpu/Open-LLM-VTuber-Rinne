"""Print names of endpoint settings an upgrade would change, without changing them."""

import argparse
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    from src.open_llm_vtuber.config_merge import decode_config, old_client_endpoint_changes

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    try:
        text = decode_config(args.config.read_bytes())[0]
        changes = old_client_endpoint_changes(args.config, text)
    except Exception as exc:
        print(f"Could not inspect configuration ({type(exc).__name__}).", file=sys.stderr)
        return 1
    for change in changes:
        print(".".join(change.path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

