"""Optional exact-match response cache in SQLite.

This is a client-side cache: an identical request is answered from disk and never reaches the
model. It complements provider prompt caching, which still calls the model but reuses the
processed prompt prefix.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import asdict, replace

from .types import CallResult


class ResponseCache:
    def __init__(self, path: str = ".response_cache.sqlite3", ttl_seconds: int = 3600):
        self.ttl = ttl_seconds
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS responses "
            "(key TEXT PRIMARY KEY, created REAL NOT NULL, payload TEXT NOT NULL)"
        )
        self._db.commit()

    @staticmethod
    def key(model: str, static_text: str, question: str) -> str:
        blob = json.dumps([model, static_text, question], ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def get(self, key: str) -> CallResult | None:
        with self._lock:
            row = self._db.execute(
                "SELECT created, payload FROM responses WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        created, payload = row
        if time.time() - created > self.ttl:
            return None
        return replace(CallResult(**json.loads(payload)), from_response_cache=True)

    def put(self, key: str, result: CallResult) -> None:
        payload = json.dumps(asdict(replace(result, from_response_cache=False)))
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO responses (key, created, payload) VALUES (?, ?, ?)",
                (key, time.time(), payload),
            )
            self._db.commit()

    def clear(self) -> None:
        with self._lock:
            self._db.execute("DELETE FROM responses")
            self._db.commit()

    def close(self) -> None:
        self._db.close()
