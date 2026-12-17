import json
import logging
import threading
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Callable, Generator
from dataclasses import dataclass, field
from datetime import datetime
from functools import wraps
from typing import Any, Concatenate

from camel.agents import ChatAgent
from camel.agents.chat_agent import (
    AsyncStreamingChatAgentResponse,
    StreamingChatAgentResponse,
)
from camel.messages import BaseMessage
from camel.models.base_model import BaseModelBackend
from camel.responses import ChatAgentResponse
from pydantic import BaseModel

from ..skills.base import Skill

logger = logging.getLogger(__name__)


def locked[**P, R](
    func: Callable[Concatenate[Any, P], R],
) -> Callable[Concatenate[Any, P], R]:
    @wraps(func)
    def wrapper(self: Any, *args: P.args, **kwargs: P.kwargs) -> R:
        with self._lock:
            return func(self, *args, **kwargs)

    return wrapper


@dataclass
class AgentEntry:
    agent: ChatAgent
    last_accessed: datetime
    instance_lock: threading.Lock = field(default_factory=threading.Lock)


class BaseAgentManager(ABC):
    def __init__(self, model: BaseModelBackend):
        self.model = model
        self._lock = threading.RLock()

    def _create_agent(self, system_message: BaseMessage | str | None, **kwargs) -> ChatAgent:
        skills: list[Skill] = kwargs.pop("skills", [])
        if skills:
            skill_tools = [tool for skill in skills for tool in skill.tools]
            kwargs["tools"] = kwargs.get("tools", []) + skill_tools

            tool_instructions = "\n\n".join(s.instruction for s in skills if s.instruction)
            if tool_instructions:
                if isinstance(system_message, str | None):
                    system_message = (
                        f"{system_message}\n\n{tool_instructions}"
                        if system_message
                        else tool_instructions
                    )
                elif hasattr(system_message, "content"):
                    system_message.content = (
                        f"{system_message.content}\\n\\n{tool_instructions}"
                        if system_message.content
                        else tool_instructions
                    )

        return ChatAgent(model=self.model, system_message=system_message, **kwargs)

    @abstractmethod
    def register_agent(
        self, agent_id: str, system_message: BaseMessage | str | None = None, **kwargs
    ):
        pass

    @abstractmethod
    def get_agent_entry(self, agent_id: str) -> AgentEntry:
        pass

    @abstractmethod
    def delete_agent(self, agent_id: str) -> bool:
        pass

    @abstractmethod
    def list_agent_ids(self) -> list[str]:
        pass

    @staticmethod
    async def _wrap_async_stream(response):
        regular_content_seen = False
        async for chunk in response:
            if not regular_content_seen and chunk.msgs:
                msg = chunk.msgs[0]
                content = (msg.content or "").strip()
                # Skip leading whitespace chunks that carry neither real content
                # nor reasoning (these are the \n\n separators vLLM emits between
                # the thinking block and the actual response).
                if not content and not msg.reasoning_content:
                    continue
                if content:
                    regular_content_seen = True
            yield chunk

    @staticmethod
    def _wrap_sync_stream(response):
        regular_content_seen = False
        for chunk in response:
            if not regular_content_seen and chunk.msgs:
                msg = chunk.msgs[0]
                content = (msg.content or "").strip()
                if not content and not msg.reasoning_content:
                    continue
                if content:
                    regular_content_seen = True
            yield chunk

    def call_agent(
        self,
        agent_id: str,
        message: str,
        response_format: type[BaseModel] | None = None,
    ) -> ChatAgentResponse | Generator[ChatAgentResponse, None, None]:
        try:
            entry = self.get_agent_entry(agent_id)
            lock = entry.instance_lock
            lock.acquire()
            try:
                response = entry.agent.step(message, response_format=response_format)
                if isinstance(response, StreamingChatAgentResponse):
                    def _locked_stream() -> Generator[ChatAgentResponse, None, None]:
                        try:
                            yield from self._wrap_sync_stream(response)
                        finally:
                            lock.release()

                    return _locked_stream()
                lock.release()
                return response
            except Exception:
                lock.release()
                raise
        except Exception as e:
            raise RuntimeError(f"Agent[{agent_id}] call failed") from e

    async def acall_agent(
        self,
        agent_id: str,
        message: str,
        response_format: type[BaseModel] | None = None,
    ) -> ChatAgentResponse | AsyncGenerator[ChatAgentResponse, None]:
        try:
            entry = self.get_agent_entry(agent_id)
            lock = entry.instance_lock
            lock.acquire()
            try:
                response = await entry.agent.astep(message, response_format=response_format)
                if isinstance(response, AsyncStreamingChatAgentResponse):

                    async def _locked_async_stream() -> AsyncGenerator[ChatAgentResponse, None]:
                        try:
                            async for chunk in self._wrap_async_stream(response):
                                yield chunk
                        finally:
                            lock.release()

                    return _locked_async_stream()
                lock.release()
                return response
            except Exception:
                lock.release()
                raise
        except Exception as e:
            raise RuntimeError(f"Agent[{agent_id}] call failed") from e


class StatelessAgentManager(BaseAgentManager):
    """Agent manager that rebuilds agents per turn from Redis-persisted history.

    Each acall_agent():
      1. Loads the last max_history messages from Redis for this agent_id.
      2. Builds a fresh ChatAgent and injects that history as memory.
      3. Runs agent.astep(message).
      4. Appends only the new messages from this turn back to Redis (O(delta)).
      5. Refreshes the Redis key TTL.

    The agent object is discarded after each turn; there is no in-process
    state to evict or lose. Sessions expire automatically via Redis TTL.
    """

    def __init__(
        self,
        model: BaseModelBackend,
        redis_url: str = "redis://localhost:6379",
        ttl_seconds: int = 604800,
        max_history: int = 40,
        **redis_kwargs: Any,
    ):
        super().__init__(model)
        self._configs: dict[str, dict[str, Any]] = {}
        self._redis_url = redis_url
        self._ttl_seconds = ttl_seconds
        self._max_history = max_history
        self._redis_kwargs = redis_kwargs
        self._redis: Any = None

    def _get_redis(self) -> Any:
        if self._redis is None:
            try:
                import redis.asyncio as aioredis
            except ImportError as exc:
                raise ImportError("redis is required: pip install 'redis[asyncio]'") from exc
            self._redis = aioredis.from_url(self._redis_url, **self._redis_kwargs)
        return self._redis

    @locked
    def register_agent(
        self, agent_id: str, system_message: BaseMessage | str | None = None, **kwargs
    ):
        if agent_id in self._configs:
            raise ValueError(f"Agent {agent_id} already exists")
        self._configs[agent_id] = {"system_message": system_message, **kwargs}

    def get_agent_entry(self, agent_id: str) -> AgentEntry:
        raise NotImplementedError(
            "StatelessAgentManager has no persistent entries; use acall_agent directly"
        )

    def delete_agent(self, agent_id: str) -> bool:
        with self._lock:
            if agent_id not in self._configs:
                return False
            del self._configs[agent_id]
        try:
            import redis as sync_redis

            client = sync_redis.from_url(self._redis_url)
            client.delete(f"session:{agent_id}")
            client.close()
        except Exception:
            logger.warning("Failed to clear Redis history for agent %s", agent_id)
        return True

    @locked
    def list_agent_ids(self) -> list[str]:
        return list(self._configs.keys())

    @staticmethod
    async def _save_delta(
        agent: ChatAgent,
        n_before_step: int,
        redis: Any,
        redis_key: str,
        oai_role: Any,
    ) -> None:
        all_ctx = agent.memory.retrieve()
        new_ctx = [
            ctx
            for ctx in all_ctx[n_before_step:]
            if ctx.memory_record.role_at_backend != oai_role.SYSTEM
        ]
        if new_ctx:
            new_jsons = [
                json.dumps(ctx.memory_record.to_dict(), ensure_ascii=False) for ctx in new_ctx
            ]
            await redis.rpush(redis_key, *new_jsons)

    def _stream_then_save(
        self,
        stream_gen: AsyncGenerator[ChatAgentResponse, None],
        agent: ChatAgent,
        n_before_step: int,
        redis: Any,
        redis_key: str,
        oai_role: Any,
    ) -> AsyncGenerator[ChatAgentResponse, None]:
        async def _inner() -> AsyncGenerator[ChatAgentResponse, None]:
            async for chunk in stream_gen:
                yield chunk
            # Generator exhausted — CAMEL has now written all records to memory.
            await self._save_delta(agent, n_before_step, redis, redis_key, oai_role)
            await redis.expire(redis_key, self._ttl_seconds)

        return _inner()

    async def acall_agent(
        self,
        agent_id: str,
        message: str,
        response_format: type[BaseModel] | None = None,
    ) -> ChatAgentResponse | AsyncGenerator[ChatAgentResponse, None]:
        try:
            with self._lock:
                config = self._configs.get(agent_id)
            if config is None:
                raise KeyError(f"Agent {agent_id} not found")

            from camel.memories import MemoryRecord
            from camel.types import OpenAIBackendRole

            redis_key = f"session:{agent_id}"
            redis = self._get_redis()

            # Load windowed history (USER/ASSISTANT only — SYSTEM records are
            # never stored in Redis, see save step below).
            raw_jsons = await redis.lrange(redis_key, -self._max_history, -1)
            prev_records = [
                MemoryRecord.from_dict(json.loads(j.decode() if isinstance(j, bytes) else j))
                for j in raw_jsons
            ]

            # Build fresh agent and replay history into its in-memory storage.
            # Exclude message_window_size: we handle windowing via max_history in
            # Redis LRANGE, so the agent's own window must be unrestricted to
            # allow correct delta calculation after astep().
            system_msg = config["system_message"]
            extra_kwargs = {
                k: v
                for k, v in config.items()
                if k not in ("system_message", "message_window_size")
            }
            agent = self._create_agent(system_msg, **extra_kwargs)
            # ChatAgent.__init__ calls init_messages() which writes the SYSTEM
            # record into memory. Count records now so delta is accurate.
            n_before_step = len(agent.memory.retrieve())
            for record in prev_records:
                agent.update_memory(record.message, record.role_at_backend, record.timestamp)
            n_before_step += len(prev_records)

            response = await agent.astep(message, response_format=response_format)

            if isinstance(response, AsyncStreamingChatAgentResponse):
                # Streaming: CAMEL writes to memory only after the generator is
                # fully consumed (record_message is called at the end of
                # _astream_response). Wrap the stream so that Redis is updated
                # once the caller has exhausted all chunks.
                return self._stream_then_save(
                    self._wrap_async_stream(response),
                    agent,
                    n_before_step,
                    redis,
                    redis_key,
                    OpenAIBackendRole,
                )

            # Non-streaming: memory is already updated, save delta now.
            await self._save_delta(agent, n_before_step, redis, redis_key, OpenAIBackendRole)
            await redis.expire(redis_key, self._ttl_seconds)
            return response
        except Exception as e:
            raise RuntimeError(f"Agent[{agent_id}] call failed") from e

    def call_agent(
        self,
        agent_id: str,
        message: str,
        response_format: type[BaseModel] | None = None,
    ) -> ChatAgentResponse | Generator[ChatAgentResponse, None, None]:
        raise NotImplementedError("StatelessAgentManager is async-only; use acall_agent instead")
