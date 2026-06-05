"""Tests for TTLAgentManager and LRUAgentManager."""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from comet_agents.agents.manager import AgentEntry, LRUAgentManager, TTLAgentManager
from comet_agents.skills.base import Skill

CHAT_AGENT_PATH = "comet_agents.agents.manager.ChatAgent"


@pytest.fixture
def mock_model():
    return MagicMock()


# ---------------------------------------------------------------------------
# TTLAgentManager
# ---------------------------------------------------------------------------


class TestTTLAgentManagerRegistration:
    def test_register_creates_entry(self, mock_model):
        with patch(CHAT_AGENT_PATH):
            mgr = TTLAgentManager(model=mock_model, cleanup_interval=9999)
            mgr.register_agent("a1", "sys")
            assert "a1" in mgr.list_agent_ids()

    def test_register_passes_model_and_system_message(self, mock_model):
        with patch(CHAT_AGENT_PATH) as MockCA:
            mgr = TTLAgentManager(model=mock_model, cleanup_interval=9999)
            mgr.register_agent("a1", "hello")
            MockCA.assert_called_once_with(model=mock_model, system_message="hello")

    def test_register_raises_on_duplicate(self, mock_model):
        with patch(CHAT_AGENT_PATH):
            mgr = TTLAgentManager(model=mock_model, cleanup_interval=9999)
            mgr.register_agent("a1")
            with pytest.raises(ValueError, match="already exists"):
                mgr.register_agent("a1")

    def test_register_with_skills_appends_tools(self, mock_model):
        tool = MagicMock()
        skill = Skill(name="s", description="d", tools=[tool], instruction="")
        with patch(CHAT_AGENT_PATH) as MockCA:
            mgr = TTLAgentManager(model=mock_model, cleanup_interval=9999)
            mgr.register_agent("a1", "base", skills=[skill])
            _, kwargs = MockCA.call_args
            assert tool in kwargs.get("tools", [])

    def test_register_with_skill_instruction_appends_to_system_message(self, mock_model):
        skill = Skill(name="s", description="d", tools=[], instruction="do X")
        with patch(CHAT_AGENT_PATH) as MockCA:
            mgr = TTLAgentManager(model=mock_model, cleanup_interval=9999)
            mgr.register_agent("a1", "base", skills=[skill])
            _, kwargs = MockCA.call_args
            assert "base" in kwargs["system_message"]
            assert "do X" in kwargs["system_message"]

    def test_register_with_skill_no_base_message_uses_instruction(self, mock_model):
        skill = Skill(name="s", description="d", tools=[], instruction="only instruction")
        with patch(CHAT_AGENT_PATH) as MockCA:
            mgr = TTLAgentManager(model=mock_model, cleanup_interval=9999)
            mgr.register_agent("a1", None, skills=[skill])
            _, kwargs = MockCA.call_args
            assert kwargs["system_message"] == "only instruction"


class TestTTLAgentManagerLookup:
    def test_get_entry_returns_agent_entry(self, mock_model):
        with patch(CHAT_AGENT_PATH):
            mgr = TTLAgentManager(model=mock_model, cleanup_interval=9999)
            mgr.register_agent("a1")
            entry = mgr.get_agent_entry("a1")
            assert isinstance(entry, AgentEntry)

    def test_get_entry_updates_last_accessed(self, mock_model):
        with patch(CHAT_AGENT_PATH):
            mgr = TTLAgentManager(model=mock_model, cleanup_interval=9999)
            mgr.register_agent("a1")
            before = mgr._container["a1"].last_accessed
            entry = mgr.get_agent_entry("a1")
            assert entry.last_accessed >= before

    def test_get_entry_raises_for_missing(self, mock_model):
        with patch(CHAT_AGENT_PATH):
            mgr = TTLAgentManager(model=mock_model, cleanup_interval=9999)
            with pytest.raises(KeyError, match="not found"):
                mgr.get_agent_entry("missing")

    def test_delete_existing_returns_true(self, mock_model):
        with patch(CHAT_AGENT_PATH):
            mgr = TTLAgentManager(model=mock_model, cleanup_interval=9999)
            mgr.register_agent("a1")
            assert mgr.delete_agent("a1") is True
            assert "a1" not in mgr.list_agent_ids()

    def test_delete_missing_returns_false(self, mock_model):
        with patch(CHAT_AGENT_PATH):
            mgr = TTLAgentManager(model=mock_model, cleanup_interval=9999)
            assert mgr.delete_agent("nonexistent") is False

    def test_list_agent_ids(self, mock_model):
        with patch(CHAT_AGENT_PATH):
            mgr = TTLAgentManager(model=mock_model, cleanup_interval=9999)
            mgr.register_agent("a1")
            mgr.register_agent("a2")
            assert set(mgr.list_agent_ids()) == {"a1", "a2"}


class TestTTLAgentManagerCleanup:
    def test_cleanup_removes_expired_agents(self, mock_model):
        with patch(CHAT_AGENT_PATH):
            mgr = TTLAgentManager(model=mock_model, ttl_seconds=3600, cleanup_interval=9999)
            mgr.register_agent("expired")
            mgr.register_agent("active")
            mgr._container["expired"].last_accessed = datetime.now(UTC) - timedelta(seconds=3601)
            mgr._do_cleanup()
            assert "expired" not in mgr.list_agent_ids()
            assert "active" in mgr.list_agent_ids()

    def test_cleanup_leaves_non_expired_agents(self, mock_model):
        with patch(CHAT_AGENT_PATH):
            mgr = TTLAgentManager(model=mock_model, ttl_seconds=3600, cleanup_interval=9999)
            mgr.register_agent("fresh")
            mgr._do_cleanup()
            assert "fresh" in mgr.list_agent_ids()


class TestTTLAgentManagerCallAgent:
    def test_call_agent_returns_response(self, mock_model):
        with patch(CHAT_AGENT_PATH) as MockCA:
            mock_agent = MockCA.return_value
            mock_resp = MagicMock()
            mock_agent.step.return_value = mock_resp

            mgr = TTLAgentManager(model=mock_model, cleanup_interval=9999)
            mgr.register_agent("a1")
            result = mgr.call_agent("a1", "hello")
            assert result is mock_resp

    def test_call_agent_raises_runtime_error_for_missing(self, mock_model):
        with patch(CHAT_AGENT_PATH):
            mgr = TTLAgentManager(model=mock_model, cleanup_interval=9999)
            with pytest.raises(RuntimeError, match="call failed"):
                mgr.call_agent("nonexistent", "hi")

    async def test_acall_agent_returns_response(self, mock_model):
        with patch(CHAT_AGENT_PATH) as MockCA:
            mock_agent = MockCA.return_value
            mock_resp = MagicMock()
            mock_agent.astep = AsyncMock(return_value=mock_resp)

            mgr = TTLAgentManager(model=mock_model, cleanup_interval=9999)
            mgr.register_agent("a1")
            result = await mgr.acall_agent("a1", "hello")
            assert result is mock_resp

    async def test_acall_agent_raises_runtime_error_for_missing(self, mock_model):
        with patch(CHAT_AGENT_PATH):
            mgr = TTLAgentManager(model=mock_model, cleanup_interval=9999)
            with pytest.raises(RuntimeError, match="call failed"):
                await mgr.acall_agent("nonexistent", "hi")


# ---------------------------------------------------------------------------
# LRUAgentManager
# ---------------------------------------------------------------------------


class TestLRUAgentManager:
    def test_register_creates_entry(self, mock_model):
        with patch(CHAT_AGENT_PATH):
            mgr = LRUAgentManager(model=mock_model, max_capacity=5)
            mgr.register_agent("a1")
            assert "a1" in mgr.list_agent_ids()

    def test_register_existing_agent_moves_to_end(self, mock_model):
        with patch(CHAT_AGENT_PATH):
            mgr = LRUAgentManager(model=mock_model, max_capacity=5)
            mgr.register_agent("a1")
            mgr.register_agent("a2")
            mgr.register_agent("a1")
            assert mgr.list_agent_ids()[-1] == "a1"

    def test_register_evicts_oldest_at_capacity(self, mock_model):
        with patch(CHAT_AGENT_PATH):
            mgr = LRUAgentManager(model=mock_model, max_capacity=2)
            mgr.register_agent("a1")
            mgr.register_agent("a2")
            mgr.register_agent("a3")
            ids = mgr.list_agent_ids()
            assert "a1" not in ids
            assert "a2" in ids
            assert "a3" in ids

    def test_get_entry_moves_to_end(self, mock_model):
        with patch(CHAT_AGENT_PATH):
            mgr = LRUAgentManager(model=mock_model, max_capacity=5)
            mgr.register_agent("a1")
            mgr.register_agent("a2")
            mgr.register_agent("a3")
            mgr.get_agent_entry("a1")
            assert mgr.list_agent_ids()[-1] == "a1"

    def test_get_entry_raises_for_missing(self, mock_model):
        with patch(CHAT_AGENT_PATH):
            mgr = LRUAgentManager(model=mock_model)
            with pytest.raises(KeyError, match="not found"):
                mgr.get_agent_entry("missing")

    def test_delete_existing_returns_true(self, mock_model):
        with patch(CHAT_AGENT_PATH):
            mgr = LRUAgentManager(model=mock_model)
            mgr.register_agent("a1")
            assert mgr.delete_agent("a1") is True
            assert "a1" not in mgr.list_agent_ids()

    def test_delete_missing_returns_false(self, mock_model):
        with patch(CHAT_AGENT_PATH):
            mgr = LRUAgentManager(model=mock_model)
            assert mgr.delete_agent("nonexistent") is False

    def test_clear_empties_all_agents(self, mock_model):
        with patch(CHAT_AGENT_PATH):
            mgr = LRUAgentManager(model=mock_model)
            mgr.register_agent("a1")
            mgr.register_agent("a2")
            mgr.clear()
            assert mgr.list_agent_ids() == []

    def test_access_order_prevents_premature_eviction(self, mock_model):
        """Accessing a1 should protect it from LRU eviction when a3 is added."""
        with patch(CHAT_AGENT_PATH):
            mgr = LRUAgentManager(model=mock_model, max_capacity=2)
            mgr.register_agent("a1")
            mgr.register_agent("a2")
            mgr.get_agent_entry("a1")  # a1 becomes most-recently used
            mgr.register_agent("a3")  # should evict a2 (LRU), not a1
            ids = mgr.list_agent_ids()
            assert "a2" not in ids
            assert "a1" in ids
            assert "a3" in ids
