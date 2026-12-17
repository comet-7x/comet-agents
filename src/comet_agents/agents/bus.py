import asyncio
import inspect
import threading
import uuid
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, cast

type SyncHandler = Callable[["Message"], None]
type AsyncHandler = Callable[["Message"], Coroutine[Any, Any, None]]


@dataclass
class Message:
    topic: str
    payload: Any
    sender_id: str | None = None
    message_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))


class MessageBus:
    """
    Pub/Sub + point-to-point message broker for inter-agent communication.

    Sync handlers are invoked by publish() and apublish().
    Async handlers are only invoked by apublish() — register them when the
    calling context is always async (e.g. acall_agent pipelines).
    """

    def __init__(self):
        self._sync_handlers: dict[str, list[SyncHandler]] = {}
        self._async_handlers: dict[str, list[AsyncHandler]] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Subscribe / Unsubscribe
    # ------------------------------------------------------------------

    def subscribe(self, topic: str, handler: SyncHandler | AsyncHandler) -> Callable[[], None]:
        """Register a handler for a topic. Returns a zero-arg unsubscribe callable."""
        with self._lock:
            if inspect.iscoroutinefunction(handler):
                self._async_handlers.setdefault(topic, []).append(cast(AsyncHandler, handler))
            else:
                self._sync_handlers.setdefault(topic, []).append(cast(SyncHandler, handler))

        def _unsubscribe():
            self.unsubscribe(topic, handler)

        return _unsubscribe

    def unsubscribe(self, topic: str, handler: SyncHandler | AsyncHandler) -> bool:
        with self._lock:
            if inspect.iscoroutinefunction(handler):
                async_handler = cast(AsyncHandler, handler)
                handlers = self._async_handlers.get(topic, [])
                if async_handler not in handlers:
                    return False
                handlers.remove(async_handler)
            else:
                sync_handler = cast(SyncHandler, handler)
                handlers = self._sync_handlers.get(topic, [])
                if sync_handler not in handlers:
                    return False
                handlers.remove(sync_handler)
            return True

    # ------------------------------------------------------------------
    # Broadcast (pub/sub)
    # ------------------------------------------------------------------

    def publish(self, topic: str, payload: Any, sender_id: str | None = None) -> int:
        """
        Call all sync handlers registered for the topic.
        Async handlers are NOT called — use apublish() in async contexts.
        Returns the number of handlers invoked.
        """
        message = Message(topic=topic, payload=payload, sender_id=sender_id)
        with self._lock:
            handlers = list(self._sync_handlers.get(topic, []))
        for handler in handlers:
            handler(message)
        return len(handlers)

    async def apublish(self, topic: str, payload: Any, sender_id: str | None = None) -> int:
        """
        Call all handlers (sync + async) registered for the topic concurrently.
        Returns the total number of handlers invoked.
        """
        message = Message(topic=topic, payload=payload, sender_id=sender_id)
        with self._lock:
            sync_handlers = list(self._sync_handlers.get(topic, []))
            async_handlers = list(self._async_handlers.get(topic, []))

        for handler in sync_handlers:
            handler(message)

        if async_handlers:
            await asyncio.gather(*[h(message) for h in async_handlers])

        return len(sync_handlers) + len(async_handlers)

    # ------------------------------------------------------------------
    # Point-to-point (direct)
    # ------------------------------------------------------------------

    def send(self, target_id: str, payload: Any, sender_id: str | None = None) -> int:
        return self.publish(f"__direct__:{target_id}", payload, sender_id)

    async def asend(self, target_id: str, payload: Any, sender_id: str | None = None) -> int:
        return await self.apublish(f"__direct__:{target_id}", payload, sender_id)

    # ------------------------------------------------------------------
    # Introspection / Cleanup
    # ------------------------------------------------------------------

    def clear_topic(self, topic: str) -> None:
        with self._lock:
            self._sync_handlers.pop(topic, None)
            self._async_handlers.pop(topic, None)

    def list_topics(self) -> list[str]:
        with self._lock:
            return sorted(set(self._sync_handlers) | set(self._async_handlers))
