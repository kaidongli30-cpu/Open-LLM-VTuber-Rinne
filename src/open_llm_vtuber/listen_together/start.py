"""What Windows runs at sign-in: the recorder, with no environment and no console.

    pythonw.exe start.py --managed --folder ... --config ... [--site DIR]
"""

from __future__ import annotations

from pathlib import Path
import site
import sys


def main() -> int:
    root = Path(__file__).resolve().parents[3]
    if "--site" in sys.argv:  # packages of a virtual environment
        site.addsitedir(sys.argv[sys.argv.index("--site") + 1])
    sys.path[:0] = [str(root), str(root / "src")]
    from src.open_llm_vtuber.listen_together.recorder import main as record

    return record()


if __name__ == "__main__":
    raise SystemExit(main())
