"""Tests for StatelessAgentManager."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import fakeredis.aioredis
import pytest
from camel.memories import ContextRecord, MemoryRecord
from camel.messages import BaseMessage
from camel.types import OpenAIBackendRole

from comet_agents.agents.manager import StatelessAgentManager
from comet_agents.skills.base import Skill

CHAT_AGENT_PATH = "comet_agents.agents.manager.ChatAgent"


@pytest.fixture
def mock_model():
    return MagicMock()


@pytest.fixture
def fake_redis():
    return fakeredis.aioredis.FakeRedis()


@pytest.fixture
def manager(mock_model, fake_redis):
    mgr = StatelessAgentManager(model=mock_model)
    mgr._redis = fake_redis
    return mgr


def _mock_agent(mock_ca, ctx_records=None):
    """Wire up a ChatAgent mock.

    acall_agent calls retrieve() twice per turn:
      1st call  — count n_before_step (before astep); return [] to keep maths simple.
      2nd call  — collect delta (after astep); return ctx_records.
    """
    agent = mock_ca.return_value
    agent.update_memory = MagicMock()
    agent.astep = AsyncMock(return_value=MagicMock())
    agent.memory = MagicMock()
    agent.memory.retrieve.side_effect = [[], ctx_records or []]
    return agent


class TestStatelessAgentManagerRegistration:
    def test_register_creates_entry(self, manager):
        with patch(CHAT_AGENT_PATH):
            manager.register_agent("a1", "sys")
            assert "a1" in manager.list_agent_ids()

    def test_register_raises_on_duplicate(self, manager):
        with patch(CHAT_AGENT_PATH):
            manager.register_agent("a1")
            with pytest.raises(ValueError, match="already exists"):
                manager.register_agent("a1")

    async def test_register_with_skills_appends_tools(self, mock_model, fake_redis):
        tool = MagicMock()
        skill = Skill(name="s", description="d", tools=[tool], instruction="")
        with patch(CHAT_AGENT_PATH) as mock_ca:
            _mock_agent(mock_ca)
            mgr = StatelessAgentManager(model=mock_model)
            mgr._redis = fake_redis
            mgr.register_agent("a1", "base", skills=[skill])
            await mgr.acall_agent("a1", "hi")
            _, call_kwargs = mock_ca.call_args
            assert tool in call_kwargs.get("tools", [])

    async def test_register_with_skill_instruction_merged(self, mock_model, fake_redis):
        skill = Skill(name="s", description="d", tools=[], instruction="do X")
        with patch(CHAT_AGENT_PATH) as mock_ca:
            _mock_agent(mock_ca)
            mgr = StatelessAgentManager(model=mock_model)
            mgr._redis = fake_redis
            mgr.register_agent("a1", "base", skills=[skill])
            await mgr.acall_agent("a1", "hi")
            _, call_kwargs = mock_ca.call_args
            assert "base" in call_kwargs["system_message"]
            assert "do X" in call_kwargs["system_message"]


class TestStatelessAgentManagerLookup:
    def test_get_entry_raises_not_implemented(self, manager):
        with pytest.raises(NotImplementedError):
            manager.get_agent_entry("a1")

    def test_delete_existing_returns_true(self, manager):
        with patch(CHAT_AGENT_PATH):
            manager.register_agent("a1")
            with patch("redis.from_url") as mock_sync:
                mock_sync.return_value.delete = MagicMock()
                mock_sync.return_value.close = MagicMock()
                assert manager.delete_agent("a1") is True
            assert "a1" not in manager.list_agent_ids()

    def test_delete_missing_returns_false(self, manager):
        assert manager.delete_agent("nonexistent") is False

    def test_list_agent_ids(self, manager):
        with patch(CHAT_AGENT_PATH):
            manager.register_agent("a1")
            manager.register_agent("a2")
            assert set(manager.list_agent_ids()) == {"a1", "a2"}

    def test_call_agent_raises_not_implemented(self, manager):
        with pytest.raises(NotImplementedError):
            manager.call_agent("a1", "hi")


class TestStatelessAgentManagerCallAgent:
    async def test_acall_agent_returns_response(self, manager):
        with patch(CHAT_AGENT_PATH) as mock_ca:
            mock_resp = MagicMock()
            mock_agent = _mock_agent(mock_ca)
            mock_agent.astep = AsyncMock(return_value=mock_resp)
            manager.register_agent("a1", "sys")
            result = await manager.acall_agent("a1", "hello")
            assert result is mock_resp

    async def test_acall_agent_raises_runtime_error_for_missing(self, manager):
        with pytest.raises(RuntimeError, match="call failed"):
            await manager.acall_agent("nonexistent", "hi")

    async def test_acall_agent_unknown_agent_error_wraps_key_error(self, manager):
        with pytest.raises(RuntimeError) as exc_info:
            await manager.acall_agent("ghost", "msg")
        assert isinstance(exc_info.value.__cause__, KeyError)

    async def test_history_loaded_from_redis_before_step(self, mock_model, fake_redis):
        """Records persisted in Redis are injected into the fresh agent."""
        prev_msg = BaseMessage.make_user_message(role_name="user", content="prior turn")
        prev_record = MemoryRecord(
            message=prev_msg, role_at_backend=OpenAIBackendRole.USER, timestamp=1000.0
        )
        await fake_redis.rpush("session:a1", json.dumps(prev_record.to_dict()).encode())

        with patch(CHAT_AGENT_PATH) as mock_ca:
            mock_agent = _mock_agent(mock_ca)
            mgr = StatelessAgentManager(model=mock_model, max_history=40)
            mgr._redis = fake_redis
            mgr.register_agent("a1")
            await mgr.acall_agent("a1", "next turn")

        mock_agent.update_memory.assert_called_once()
        injected_msg = mock_agent.update_memory.call_args[0][0]
        assert injected_msg.content == "prior turn"

    async def test_new_records_appended_to_redis(self, mock_model, fake_redis):
        """Records produced by astep() are persisted to Redis after the call."""
        new_msg = BaseMessage.make_assistant_message(
            role_name="assistant", content="response text"
        )
        new_record = MemoryRecord(
            message=new_msg, role_at_backend=OpenAIBackendRole.ASSISTANT, timestamp=2000.0
        )
        ctx_record = ContextRecord(memory_record=new_record, score=1.0, timestamp=2000.0)

        with patch(CHAT_AGENT_PATH) as mock_ca:
            _mock_agent(mock_ca, ctx_records=[ctx_record])
            mgr = StatelessAgentManager(model=mock_model)
            mgr._redis = fake_redis
            mgr.register_agent("a1")
            await mgr.acall_agent("a1", "hi")

        stored = await fake_redis.lrange("session:a1", 0, -1)
        assert len(stored) == 1
        restored = MemoryRecord.from_dict(json.loads(stored[0]))
        assert restored.message.content == "response text"

    async def test_ttl_set_after_call(self, mock_model, fake_redis):
        """Redis key TTL is refreshed after each successful call."""
        resp_msg = BaseMessage.make_assistant_message(role_name="assistant", content="ok")
        resp_record = MemoryRecord(
            message=resp_msg, role_at_backend=OpenAIBackendRole.ASSISTANT, timestamp=1.0
        )
        ctx = ContextRecord(memory_record=resp_record, score=1.0, timestamp=1.0)

        with patch(CHAT_AGENT_PATH) as mock_ca:
            _mock_agent(mock_ca, ctx_records=[ctx])
            ttl = 300
            mgr = StatelessAgentManager(model=mock_model, ttl_seconds=ttl)
            mgr._redis = fake_redis
            mgr.register_agent("a1")
            await mgr.acall_agent("a1", "hello")

        key_ttl = await fake_redis.ttl("session:a1")
        assert 0 < key_ttl <= ttl

    async def test_max_history_limits_loaded_records(self, mock_model, fake_redis):
        """Only the last max_history records are loaded from Redis."""
        for i in range(5):
            msg = BaseMessage.make_user_message(role_name="user", content=f"msg{i}")
            record = MemoryRecord(
                message=msg, role_at_backend=OpenAIBackendRole.USER, timestamp=float(i)
            )
            await fake_redis.rpush("session:a1", json.dumps(record.to_dict()).encode())

        with patch(CHAT_AGENT_PATH) as mock_ca:
            mock_agent = _mock_agent(mock_ca)
            mgr = StatelessAgentManager(model=mock_model, max_history=3)
            mgr._redis = fake_redis
            mgr.register_agent("a1")
            await mgr.acall_agent("a1", "latest")

        assert mock_agent.update_memory.call_count == 3
        first_injected = mock_agent.update_memory.call_args_list[0][0][0]
        assert first_injected.content == "msg2"  # first of the last 3


class TestStatelessAgentManagerSerializationRoundtrip:
    def test_user_message_roundtrip(self):
        msg = BaseMessage.make_user_message(role_name="user", content="hello tool")
        record = MemoryRecord(
            message=msg, role_at_backend=OpenAIBackendRole.USER, timestamp=9999.0
        )
        serialized = json.dumps(record.to_dict())
        restored = MemoryRecord.from_dict(json.loads(serialized))
        assert restored.message.content == "hello tool"
        assert restored.role_at_backend == OpenAIBackendRole.USER
        assert restored.timestamp == 9999.0

    def test_assistant_message_roundtrip(self):
        msg = BaseMessage.make_assistant_message(role_name="assistant", content="I found X")
        record = MemoryRecord(
            message=msg, role_at_backend=OpenAIBackendRole.ASSISTANT, timestamp=1234.0
        )
        serialized = json.dumps(record.to_dict())
        restored = MemoryRecord.from_dict(json.loads(serialized))
        assert restored.message.content == "I found X"
        assert restored.role_at_backend == OpenAIBackendRole.ASSISTANT
