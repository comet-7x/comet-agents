import copy
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any


@dataclass
class StateEntry:
    value: Any
    expires_at: datetime | None = None


class SharedState:
    def __init__(self, cleanup_interval: int = 60):
        self._store: dict[str, dict[str, StateEntry]] = {}
        self._lock = threading.RLock()
        self._cleanup_interval = cleanup_interval
        threading.Thread(target=self._cleanup_loop, daemon=True).start()

    def set(self, namespace: str, key: str, value: Any, ttl: int | None = None) -> None:
        expires_at = datetime.now(UTC) + timedelta(seconds=ttl) if ttl is not None else None
        with self._lock:
            if namespace not in self._store:
                self._store[namespace] = {}
            self._store[namespace][key] = StateEntry(value=value, expires_at=expires_at)

    def get(self, namespace: str, key: str, default: Any = None) -> Any:
        with self._lock:
            entry = self._store.get(namespace, {}).get(key)
            if entry is None or self._is_expired(entry):
                return default
            return entry.value

    def delete(self, namespace: str, key: str) -> bool:
        with self._lock:
            ns = self._store.get(namespace)
            if ns is None or key not in ns:
                return False
            del ns[key]
            return True

    def exists(self, namespace: str, key: str) -> bool:
        with self._lock:
            entry = self._store.get(namespace, {}).get(key)
            return entry is not None and not self._is_expired(entry)

    def get_all(self, namespace: str) -> dict[str, Any]:
        with self._lock:
            return {
                k: v.value
                for k, v in self._store.get(namespace, {}).items()
                if not self._is_expired(v)
            }

    def clear_namespace(self, namespace: str) -> None:
        with self._lock:
            self._store.pop(namespace, None)

    def snapshot(self, namespace: str) -> dict[str, StateEntry]:
        with self._lock:
            return copy.deepcopy(
                {k: v for k, v in self._store.get(namespace, {}).items() if not self._is_expired(v)}
            )

    def restore(self, namespace: str, snapshot: dict[str, StateEntry]) -> None:
        with self._lock:
            self._store[namespace] = copy.deepcopy(snapshot)

    def _is_expired(self, entry: StateEntry) -> bool:
        return entry.expires_at is not None and datetime.now(UTC) >= entry.expires_at

    def _cleanup(self) -> None:
        now = datetime.now(UTC)
        with self._lock:
            for ns in list(self._store.keys()):
                self._store[ns] = {
                    k: v
                    for k, v in self._store[ns].items()
                    if v.expires_at is None or now < v.expires_at
                }
                if not self._store[ns]:
                    del self._store[ns]

    def _cleanup_loop(self) -> None:
        while True:
            time.sleep(self._cleanup_interval)
            self._cleanup()
