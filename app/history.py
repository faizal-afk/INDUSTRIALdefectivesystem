"""Tiny JSON-file store for recent inspections."""
import json
import threading
from datetime import datetime
from pathlib import Path

_lock = threading.Lock()
MAX_ITEMS = 50


def _file(folder):
    return Path(folder) / "history.json"


def load(folder):
    f = _file(folder)
    if not f.exists():
        return []
    try:
        return json.loads(f.read_text())
    except (ValueError, OSError):
        return []


def add(folder, entry):
    with _lock:
        items = load(folder)
        entry = dict(entry, time=datetime.now().strftime("%b %d, %Y %H:%M"))
        items.insert(0, entry)
        _file(folder).write_text(json.dumps(items[:MAX_ITEMS], indent=1))
    return entry


def clear(folder):
    with _lock:
        _file(folder).write_text("[]")
