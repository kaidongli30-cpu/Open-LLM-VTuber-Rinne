"""Private QQ companion files. No model or platform dependencies."""
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time
from uuid import uuid4

STICKER_TAG = re.compile(r"\[表情包:([^\]\r\n]*)\]")
STICKER_RECENT_KEEP = 5  # newest-first names kept in state.json under "recent"


def read_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return default


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid4().hex + '.tmp')
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
        for attempt in range(10):
            try:
                temporary.replace(path)
                return
            except (PermissionError, OSError):
                if attempt == 9:
                    raise
                time.sleep(.02)
    finally:
        temporary.unlink(missing_ok=True)


class CompanionStore:
    def __init__(self, root):
        self.root = Path(root)
        self.stickers = self.root / 'stickers'

    @contextmanager
    def _lock(self, path=None):
        path = Path(path) if path is not None else self.stickers / ".catalog.lock"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a+b") as stream:
            if stream.tell() == 0:
                stream.write(b'0')
                stream.flush()
            stream.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                stream.seek(0)
                if os.name == 'nt':
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def switches(self):
        data = read_json(self.root / 'companion_switches.json', {})
        if not isinstance(data, dict):
            data = {}
        return {key: data.get(key) is True for key in ('proactive', 'stickers')}

    def _catalog(self):
        data = read_json(self.stickers / 'catalog.json', {'version': 1, 'items': []})
        if not isinstance(data, dict) or not isinstance(data.get('items'), list):
            return {'version': 1, 'items': []}
        return data

    def _path(self, row):
        relative = Path(str(row.get('file', '')))
        if relative.is_absolute() or not relative.parts or relative.parts[0] not in ('library', 'dropped'):
            return None
        path = (self.stickers / relative).resolve()
        if not path.is_relative_to(self.stickers.resolve()) or not path.is_file():
            return None
        return path

    def available(self):
        rows = []
        for row in self._catalog()['items']:
            if not isinstance(row, dict) or row.get('dropped') or not row.get('description'):
                continue
            line = str(row.get('name', '')) + '：' + str(row['description'])
            checked = row.get('precheck')
            if not isinstance(checked, dict):
                continue
            if (checked.get('status') != 'passed'
                    or checked.get('line_sha256') != hashlib.sha256(line.encode()).hexdigest()):
                continue
            path = self._path(row)
            if path is not None and Path(row['file']).parts[0] == 'library':
                rows.append({**row, 'path': str(path)})
        return rows

    def find(self, name, require_enabled=True):
        if require_enabled and not self.switches()['stickers']:
            return None
        return next((row for row in self.available() if row['name'] == name), None)

    def status_line(self):
        return f"表情包：{'开' if self.switches()['stickers'] else '关'}（能用 {len(self.available())} 张）"

    def _pools(self):
        """("absent" | "invalid" | "ok", data) for stickers/pools.json: {"version": 1, "everyday": [name, ...]}."""
        path = self.stickers / 'pools.json'
        if not path.exists():
            return 'absent', {}
        data = read_json(path, None)
        if not isinstance(data, dict) or not isinstance(data.get('everyday'), list):
            return 'invalid', {}
        return 'ok', data

    def pools_state(self):
        return self._pools()[0]

    def everyday_names(self):
        """Names in the "everyday" pile she can use right now, in the file's order. No (valid) file, no names."""
        state, data = self._pools()
        if state != 'ok':
            return []
        usable = {row['name'] for row in self.available()}
        names = []
        for name in data['everyday']:
            if isinstance(name, str) and name in usable and name not in names:
                names.append(name)
        return names

    def recent_sent(self):
        """Names she really sent lately, newest first, at most STICKER_RECENT_KEEP. An old state file (only
        last_sent) still works: it gives that one name."""
        state = read_json(self.stickers / 'state.json', {})
        if not isinstance(state, dict):
            return []
        names = state.get('recent')
        if not isinstance(names, list):
            latest = state.get('last_sent')
            names = [latest.get('name')] if isinstance(latest, dict) else []
        result = []
        for name in names:
            if isinstance(name, str) and name and name not in result:
                result.append(name)
        return result[:STICKER_RECENT_KEEP]

    def mark_sent(self, name):
        with self._lock():
            row = self.find(name, require_enabled=False)
            if row is None:
                raise ValueError('sticker_no_longer_available')
            recent = [name] + [old for old in self.recent_sent() if old != name]
            save_json(self.stickers / 'state.json', {
                'last_sent': {'name': name, 'sha256': row['sha256'], 'at': datetime.now().astimezone().isoformat()},
                'recent': recent[:STICKER_RECENT_KEEP]})

    def drop_last(self):
        with self._lock():
            state = read_json(self.stickers / 'state.json', {})
            latest = state.get('last_sent', {}) if isinstance(state, dict) else {}
            if not latest:
                return '⚙ 最近没发过表情包'
            catalog = self._catalog()
            row = next((item for item in catalog['items'] if item.get('name') == latest.get('name')
                        and item.get('sha256') == latest.get('sha256')), None)
            if row is None or row.get('dropped'):
                return '⚙ 最近的表情包已经停用'
            source = self._path(row)
            if source is None:
                return '⚙ 最近的表情包文件暂不可用'
            directory = self.stickers / 'dropped'
            directory.mkdir(exist_ok=True)
            destination = directory / source.name
            if destination.exists():
                destination = directory / (source.stem + '_' + uuid4().hex[:8] + source.suffix)
            original_file = row['file']
            source.replace(destination)
            row.update(file='dropped/' + destination.name, dropped=True)
            try:
                save_json(self.stickers / 'catalog.json', catalog)
            except Exception:
                destination.replace(source)
                row['file'] = original_file
                raise
            return '⚙ 已停用最近的表情包'

    def take_test_request(self):
        path = self.root / 'runtime/sticker_test.request'
        claimed = path.with_name('sticker_test.claimed.' + uuid4().hex)
        try:
            path.replace(claimed)
        except FileNotFoundError:
            return None
        try:
            return claimed.read_text(encoding='utf-8-sig').strip()[:128]
        finally:
            claimed.unlink(missing_ok=True)

    def apply_switches(self, *, proactive, stickers):
        """Write the plugin settings where the backend reads them (companion_switches.json)."""
        path = self.root / 'companion_switches.json'
        data = read_json(path, {})
        if not isinstance(data, dict):
            data = {}
        data.update(proactive=bool(proactive), stickers=bool(stickers))
        save_json(path, data)

    def seed_from(self, pack):
        """Unpack the bundled stickers into a folder that has no catalog yet. An existing catalog.json is
        never touched, so stickers removed with /drop stay removed after restarts and updates."""
        pack, target = Path(pack), self.stickers / 'catalog.json'
        catalog = read_json(pack / 'catalog.json', None)
        if target.exists() or not isinstance(catalog, dict) or not isinstance(catalog.get('items'), list):
            return False
        with self._lock():
            if target.exists():
                return False
            library = self.stickers / 'library'
            library.mkdir(parents=True, exist_ok=True)
            for source in sorted((pack / 'library').glob('*.gif')):
                shutil.copyfile(source, library / source.name)
            if (pack / 'pools.json').is_file():
                shutil.copyfile(pack / 'pools.json', self.stickers / 'pools.json')
            save_json(target, catalog)  # written last: a half-copied pack is never offered
        return True

    def log(self, event, details=None):
        allowed = {'kind', 'result', 'reason', 'tokens', 'estimated_cny', 'sticker',
                   'visible', 'name_sha256', 'error_type'}
        safe = {key: value for key, value in (details or {}).items() if key in allowed}
        directory = self.root / 'runtime/logs'
        directory.mkdir(parents=True, exist_ok=True)
        with self._lock(directory / '.append.lock'), (directory / 'qq_proactive.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'at': datetime.now().astimezone().isoformat(),
                                     'event': event, **safe}, ensure_ascii=False) + '\n')
