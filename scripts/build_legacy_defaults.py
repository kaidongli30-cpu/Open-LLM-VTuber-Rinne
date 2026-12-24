"""Regenerate ``src/open_llm_vtuber/legacy_defaults.json`` from public history.

The table stores digests of the values every older release shipped, so an
import can tell the user's own choices from untouched defaults without the old
folder's git history, and the names of the assets and plugins any release
shipped, so only the user's own additions are reported.  Run it inside a clone
that has the public commits::

    python scripts/build_legacy_defaults.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from open_llm_vtuber.config_merge import (  # noqa: E402
    DEFAULTS_FILE,
    RETIRED_WATCH_FIELDS,
    WATCH,
    decode_config,
    load_plain,
    value_digest,
)

# Git blobs of every shipped ``conf.yaml`` (and of the template, for the
# 2026-09-23 builds that left ``conf.yaml`` for the user to create from it).
RELEASES = {
    # No diary approval step: 1.2.1 builds, 2026-08-18 to 2026-09-23.
    "1.2.1": (
        "3a5382a8a24b9b2c6d7e1a67634592e3935dc46a",
        "c3ca1e09687d80bbf19365766111a77f66a851c5",
        "b9d577527d8e602ec2f572b9630c54f32356b253",
        "05b7a943b9be00c6779639b62a573debcc74d02a",
        "8e1b439e79d7c7d9c9399ab825177b479a6cf9d6",
        "683c241ebffa40a606de683ac1dd43d56dd800a7",
        "0321736cba2298b778270737bf6fa6fa169de5fc",
        "a713a8a280aed053605346ee938794468f607232",
        "5df3584f5e86625f38a845ba304df058f9bfdc21",
        "11608711e4b58ad276d5b63709814639b508ddb4",
        "3fd7d98f8e08ee60f436c43983e8bc34edd21f31",
        "e82030d3f67ba2c02991c056f5c240a6292f92cc",
    ),
    # Diary approval step present: late 1.2.x, 2.0.x and 2.1.x.
    "1.2.2-2.1": (
        "b7932a9871cac1846957909ae1d1d0e8a37715f1",
        "f882cb4102c38f445e15cb89a6374e3f49ec514b",
        "0b487bb6a7d1a725b459225c213f04edb311d831",
        "672a7bfe0868a9b5f56e4101b9e0597eb805cadb",
        "66c3526ebaebf6a40170b7bbba80594657781dc2",
    ),
    "2.2": ("d9b0664367fa5ad36481fc2f5208c7dd639ac914",),
    # 3.0.0, 3.0.3 to 3.0.5, 3.0.6 and 3.1.0. The installed packages all declare 3.0.0.
    "3.0": (
        "e99d9c9ba873f4222355653aad53bb6773c0a9d2",
        "c2b87ce313a8f076ca5b16aa1c0d83580591819d",
        "ff740afc79b2948593aec1ba68391eddd4d01e60",
        "764b31fe7488e59bd96dc659226bbd3a33a1e565",
    ),
}
# The public branch around 3.0.0; its history holds every public build.
PUBLIC_HISTORY = "8d3424e6877e8d7a461a3f8d54a8f0cb470ec2d9"
ASSET_FOLDERS = ("backgrounds", "avatars", "characters", "live2d-models")


def _git(*arguments: str) -> bytes:
    return subprocess.run(
        ["git", "-c", "core.quotepath=false", *arguments],
        cwd=ROOT,
        check=True,
        capture_output=True,
    ).stdout


def shipped_names() -> dict[str, list[str]]:
    names: dict[str, set[str]] = {folder: set() for folder in ASSET_FOLDERS}
    listing = _git(
        "log",
        "--pretty=format:",
        "--name-only",
        "--no-renames",
        PUBLIC_HISTORY,
        "--",
        *ASSET_FOLDERS,
    )
    for line in listing.decode("utf-8").splitlines():
        parts = line.split("/")
        if len(parts) > 1 and parts[0] in names:
            names[parts[0]].add(parts[1])
    plugins: set[str] = set()
    for commit in _git(
        "log", "--format=%H", PUBLIC_HISTORY, "--", "mcp_servers.json"
    ).split():
        servers = json.loads(_git("show", f"{commit.decode()}:mcp_servers.json"))
        plugins.update(servers["mcp_servers"])
    return {
        **{folder: sorted(names[folder]) for folder in ASSET_FOLDERS},
        "plugins": sorted(plugins),
    }


def _leaves(node, path=()):
    if isinstance(node, dict) and node:
        for key, value in node.items():
            if path == WATCH and key in RETIRED_WATCH_FIELDS:
                continue
            yield from _leaves(value, (*path, str(key)))
    else:
        yield ".".join(path), node


def build() -> dict:
    defaults: dict[str, dict[str, list[str]]] = {}
    for release, blobs in RELEASES.items():
        values: dict[str, set[str]] = {}
        for blob in blobs:
            raw = _git("cat-file", "blob", blob)
            for path, value in _leaves(load_plain(decode_config(raw)[0])):
                values.setdefault(path, set()).add(value_digest(value))
        defaults[release] = {path: sorted(values[path]) for path in sorted(values)}
    return {
        "sources": {name: list(blobs) for name, blobs in RELEASES.items()},
        "shipped": shipped_names(),
        "defaults": defaults,
    }


def main() -> int:
    table = build()
    DEFAULTS_FILE.write_text(
        json.dumps(table, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for release, values in table["defaults"].items():
        print(f"{release}: {len(values)} settings")
    print({kind: len(names) for kind, names in table["shipped"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
