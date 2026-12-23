"""Characters met in other episodes of the same show (MON-336).

Only what is already in the perception cache is read: nothing is asked and
nothing is written.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re

from loguru import logger

VIDEO_SUFFIXES = frozenset(
    ".mp4 .mkv .avi .mov .wmv .flv .webm .m4v .ts .m2ts .rmvb".split()
)
# A character is carried once this many slices mention the name.
MIN_SLICES = 2
MAX_CARRIED = 12

_SEASON_DIR = re.compile(
    r"(?:season|series)[ ._-]*\d{1,2}|s\d{1,2}|\d{1,2}(?:st|nd|rd|th)[ ._-]*season"
    r"|第\s*[0-9一二三四五六七八九十]{1,3}\s*[季期]",
    re.IGNORECASE,
)
_EXTRA_DIR = re.compile(
    r"movies?|oad|ova|specials?|sp|剧场版|劇場版|番外篇?|特别篇|特典", re.IGNORECASE
)
_EPISODE = re.compile(
    r"(?<![A-Za-z0-9])S\d{1,2}[ ._-]*(?:E\d{1,3}|OAD|OVA|SP\d*)(?![A-Za-z])"
    r"|(?<![A-Za-z])EP[ ._-]?\d{1,3}(?![A-Za-z0-9])"
    r"|第\s*[0-9零一二三四五六七八九十百]{1,4}\s*[话話集]",
    re.IGNORECASE,
)
# Extra episodes: listed after the numbered ones, so that a character is first
# described the way the story introduced them.
_SPECIAL = re.compile(r"(?<![A-Za-z])(?:OAD|OVA|SP\d*)(?![A-Za-z])", re.IGNORECASE)
_RECORD_FILE = re.compile(r"(\d{5})_(watch-perception-v(\d+))_.*\.json")

# Ways of pointing at somebody that are not names. A wrong drop only means one
# name less is carried, so the lists lean towards dropping.
_NOT_A_NAME = re.compile(
    "男|女|少年|青年|老人|老头|老太|大叔|大妈|大婶|婶|阿姨|叔叔|伯伯|舅|姑娘|姑姑|爷爷|奶奶"
    "|父|母|爸|妈|妹|弟|姐|姊|哥|兄|姉|娘|丈夫|妻|老公|老婆|おじ|おば|赤ちゃん"
    "|员|員|兵|队长|隊長|舰长|艦長|校长|部长|社长|班长|店長|司令|指挥|指揮|长官|警官|解析官|副官|教官"
    "|医生|醫生|医师|医者|护士|看護|老师|老師|先生|教师|同学|学生|生徒|司机|警察|记者|主持|播音|广播|解说"
    "|旁白|画外|ナレー|アナウンサー|声|路人|众人|群众|敌人|黑衣人|年人|主人|主角|ヒロイン|ヒーロー"
    "|反派|角色|人物|怪物|机器人|小孩|孩子|子供|子ども|婴儿|精灵|精霊|天使|国王|公主|博士|首相|总统"
    "|玩偶|手偶|人偶|发|髪|瞳|眼镜|马尾|神秘|陌生|某|无名|未知|不确定|不確か|謎"
    "|的|の|们|たち|達"
)
_NOT_A_NAME_WORDS = frozenset(
    (
        "man men woman women girl girls boy boys lady guy guys soldier soldiers "
        "doctor nurse teacher professor student students officer captain commander "
        "admiral announcer narrator reporter host voice mother father mom mum dad "
        "sister brother sisters brothers wife husband daughter son grandma grandpa "
        "uncle aunt cousin friend protagonist hero heroine villain enemy monster "
        "robot person people child children kid kids baby stranger clerk waiter "
        "waitress driver police cop guard guards member members crew staff "
        "passerby crowd unknown mysterious unnamed uncertain spirit agent boss "
        "chief president principal king queen prince princess puppet doll hair "
        "haired eyes uniform glasses blonde redhead the"
    ).split()
)
_PRONOUNS = frozenset("他她它我你爸妈哥姐弟妹兄娘爹父母神人")
_LOOKS = re.compile(
    r"发(?![现生出射动布言])|髪|眼|瞳|马尾|辫|ツインテ|ポニーテール|目"
    r"|hair|eye|ponytail|twintail|blonde",
    re.IGNORECASE,
)


def is_name(name: str) -> bool:
    """False for "the blond man", "soldier", "mother" and the like."""

    name = name.strip()
    if not name or len(name) > 24 or name in _PRONOUNS:
        return False
    if any(mark in name for mark in "/／、，,()（）&+"):
        return False
    if _NOT_A_NAME.search(name):
        return False
    words = re.findall(r"[a-z]+", name.casefold())
    if any(word in _NOT_A_NAME_WORDS for word in words):
        return False
    if words[:1] in (["a"], ["an"]) or "'s" in name.casefold():
        return False
    # "Student A", "passer-by 2": a letter or number after Chinese characters.
    return not re.search(r"[一-鿿ぁ-ヿ]\s*[A-Za-z0-9甲乙丙丁]$", name)


def _mention(name: str) -> re.Pattern:
    """Finds ``name``; a Latin name must not be a piece of a longer word."""

    left = r"(?<![A-Za-z])" if name[0].isascii() and name[0].isalpha() else ""
    right = r"(?![A-Za-z])" if name[-1].isascii() and name[-1].isalpha() else ""
    return re.compile(left + re.escape(name) + right, re.IGNORECASE)


def same_person(first: str, second: str) -> bool:
    """One name is the other, or a part of it (given name and full name)."""

    if first.casefold() == second.casefold():
        return True
    short, long = sorted((first, second), key=len)
    if len(short) < 2 or not is_name(short) or not is_name(long):
        return False
    return bool(_mention(short).search(long))


def pick_cast(episodes) -> list[tuple[str, str, int]]:
    """``(name, description, slices mentioning it)``, most mentioned first.

    ``episodes`` holds one list of slice records per episode, in order.
    """

    descriptions: dict[str, list[str]] = {}
    texts = []
    for records in episodes:
        for record in records:
            for item in record.get("new_cast") or []:
                name = str(item.get("name") or "").strip()
                if is_name(name):
                    desc = str(item.get("desc") or "").strip()
                    descriptions.setdefault(name, []).append(desc)
            texts.append(
                "\n".join(
                    [str(record.get("clip_summary") or "")]
                    + [str(m.get("what") or "") for m in record.get("moments") or []]
                    + [str(record.get("dialogue_gist") or "")]
                )
            )
    order = list(descriptions)
    mentioned = {}
    for name in order:
        pattern = _mention(name)
        mentioned[name] = {i for i, text in enumerate(texts) if pattern.search(text)}

    longer = {
        name: [
            other
            for other in order
            if len(other) > len(name) and same_person(name, other)
        ]
        for name in order
    }
    # A family name inside two different full names belongs to nobody.
    ambiguous = {
        name
        for name, others in longer.items()
        if any(not same_person(a, b) for a in others for b in others)
    }
    groups: list[list[str]] = []
    for name in order:
        if name in ambiguous:
            continue
        joined = [g for g in groups if any(same_person(name, other) for other in g)]
        merged = [other for group in joined for other in group] + [name]
        groups = [g for g in groups if g not in joined] + [merged]

    picked = []
    for group in groups:
        slices = set().union(*(mentioned[name] for name in group))
        if len(slices) < MIN_SLICES:
            continue
        members = sorted(group, key=order.index)
        shown = max(members, key=lambda name: (len(mentioned[name]), -len(name)))
        every = [desc for name in members for desc in descriptions[name] if desc]
        desc = next((d for d in every if _LOOKS.search(d)), every[0] if every else "")
        picked.append((shown, desc, len(slices), order.index(members[0])))
    picked.sort(key=lambda item: (-item[2], item[3]))
    return [(name, desc, count) for name, desc, count, _ in picked[:MAX_CARRIED]]


def _natural(path: Path) -> list:
    return [
        int(part) if part.isdigit() else part
        for part in re.split(r"(\d+)", str(path).casefold())
    ]


def _listing(folder: Path) -> tuple[list[Path], list[Path]]:
    """One level of ``folder``: its video files and its folders."""

    videos, folders = [], []
    with os.scandir(folder) as entries:
        for entry in entries:
            path = Path(folder) / entry.name
            if entry.is_dir():
                folders.append(path)
            elif path.suffix.casefold() in VIDEO_SUFFIXES:
                videos.append(path)
    videos.sort(key=lambda p: (bool(_SPECIAL.search(p.stem)), _natural(p)))
    return videos, sorted(folders, key=_natural)


def _episode_prefix(path: Path) -> str | None:
    """What stands before the episode mark, or None without a mark."""

    match = _EPISODE.search(path.stem)
    if match is None:
        return None
    return path.stem[: match.start()].strip(" ._-[]()【】").casefold()


def sibling_videos(video_path: str | Path) -> list[Path]:
    """The other videos of the same show, found at most two levels away.

    A folder named like a season makes its parent the whole show; anything
    else only counts files that share the title before an episode mark, so the
    unrelated films of an ordinary folder never meet.
    """

    current = Path(video_path)
    folder, root = current.parent, current.parent.parent
    in_season = bool(_SEASON_DIR.fullmatch(folder.name.strip()))
    in_extras = bool(_EXTRA_DIR.fullmatch(folder.name.strip()))
    found: list[Path] = []
    # Never treat a whole drive as one show.
    if (in_season or in_extras) and root != root.parent:
        seasons, extras = [], []
        for child in _listing(root)[1]:
            if _SEASON_DIR.fullmatch(child.name.strip()):
                seasons.append(child)
            elif _EXTRA_DIR.fullmatch(child.name.strip()):
                extras.append(child)
        if seasons:
            for child in seasons + extras:
                found.extend(_listing(child)[0])
    if not found:
        prefix = _episode_prefix(current)
        if prefix is None:
            return []
        found = [p for p in _listing(folder)[0] if _episode_prefix(p) == prefix]
    own = os.path.normcase(str(current))
    return [p for p in found if os.path.normcase(str(p)) != own]


def _records(folder: Path, current_version: str) -> list[dict]:
    """One usable record per slice, the current prompt's before older ones.

    A file that cannot be read is passed over: it stays broken, and it must not
    cost the show its whole list from then on.
    """

    files: dict[int, list[tuple[bool, int, str]]] = {}
    for name in os.listdir(folder):
        match = _RECORD_FILE.fullmatch(name)
        if match:
            index, version = int(match[1]), int(match[3])
            files.setdefault(index, []).append(
                (match[2] != current_version, -version, name)
            )
    records = []
    for index in sorted(files):
        for *_, name in sorted(files[index]):
            try:
                record = json.loads((folder / name).read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                logger.warning(
                    "[陪看] 一份看过的记录读不了，跳过：{}，{}",
                    name,
                    type(exc).__name__,
                )
                continue
            if isinstance(record, dict) and record.get("status") == "ok":
                records.append(record)
                break
    return records


def carried_cast(video, cache, current_version: str) -> list[tuple[str, str, int]]:
    """Who the other episodes made known; empty when they cannot be looked up."""

    try:
        others = sibling_videos(video.path)
        if not others or not cache.root.is_dir():
            return []
        seen = set(os.listdir(cache.root))
        episodes = []
        for path in others:
            other = type(video).from_path(str(path), 0.0)
            if other.fingerprint not in seen:
                continue
            # The folder the cache itself would use (it differs by language).
            folder = cache.path(other, 0, "any").parent
            if folder.is_dir():
                episodes.append(_records(folder, current_version))
        return pick_cast(episodes)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[陪看] 前几集的人物名单没读到：{}", type(exc).__name__)
        return []
