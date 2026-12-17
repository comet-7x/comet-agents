"""Tests for src.agents.state.SharedState."""

from datetime import UTC, datetime, timedelta

import pytest

from comet_agents.agents.state import SharedState, StateEntry


@pytest.fixture
def state():
    return SharedState(cleanup_interval=9999)


class TestSharedStateBasics:
    def test_set_and_get(self, state):
        state.set("ns", "k", "v")
        assert state.get("ns", "k") == "v"

    def test_get_returns_none_for_missing_key(self, state):
        assert state.get("ns", "missing") is None

    def test_get_returns_default_for_missing_key(self, state):
        assert state.get("ns", "missing", "fallback") == "fallback"

    def test_get_returns_none_for_missing_namespace(self, state):
        assert state.get("no_ns", "k") is None

    def test_set_overwrites_existing_value(self, state):
        state.set("ns", "k", "old")
        state.set("ns", "k", "new")
        assert state.get("ns", "k") == "new"

    def test_set_multiple_keys_in_namespace(self, state):
        state.set("ns", "a", 1)
        state.set("ns", "b", 2)
        assert state.get("ns", "a") == 1
        assert state.get("ns", "b") == 2

    def test_delete_existing_key_returns_true(self, state):
        state.set("ns", "k", "v")
        assert state.delete("ns", "k") is True
        assert state.get("ns", "k") is None

    def test_delete_missing_key_returns_false(self, state):
        assert state.delete("ns", "nonexistent") is False

    def test_delete_missing_namespace_returns_false(self, state):
        assert state.delete("no_ns", "k") is False

    def test_exists_true_for_present_key(self, state):
        state.set("ns", "k", "v")
        assert state.exists("ns", "k") is True

    def test_exists_false_for_missing_key(self, state):
        assert state.exists("ns", "k") is False

    def test_get_all_returns_all_values(self, state):
        state.set("ns", "a", 1)
        state.set("ns", "b", 2)
        assert state.get_all("ns") == {"a": 1, "b": 2}

    def test_get_all_returns_empty_for_unknown_namespace(self, state):
        assert state.get_all("no_ns") == {}

    def test_clear_namespace_removes_all_keys(self, state):
        state.set("ns", "k1", "v1")
        state.set("ns", "k2", "v2")
        state.clear_namespace("ns")
        assert state.get_all("ns") == {}

    def test_clear_namespace_does_not_affect_others(self, state):
        state.set("ns1", "k", "v")
        state.set("ns2", "k", "v")
        state.clear_namespace("ns1")
        assert state.get("ns2", "k") == "v"


class TestSharedStateTTL:
    def _expire(self, state, namespace, key):
        """Force-expire an entry by backdating its expiry."""
        with state._lock:
            state._store[namespace][key].expires_at = datetime.now(UTC) - timedelta(seconds=1)

    def test_value_accessible_within_ttl(self, state):
        state.set("ns", "k", "v", ttl=3600)
        assert state.get("ns", "k") == "v"

    def test_expired_value_returns_default(self, state):
        state.set("ns", "k", "v", ttl=1)
        self._expire(state, "ns", "k")
        assert state.get("ns", "k") is None

    def test_expired_value_not_in_exists(self, state):
        state.set("ns", "k", "v", ttl=1)
        self._expire(state, "ns", "k")
        assert state.exists("ns", "k") is False

    def test_get_all_excludes_expired_entries(self, state):
        state.set("ns", "active", "yes")
        state.set("ns", "expired", "no", ttl=1)
        self._expire(state, "ns", "expired")
        result = state.get_all("ns")
        assert "active" in result
        assert "expired" not in result

    def test_cleanup_removes_expired_entries(self, state):
        state.set("ns", "active", "yes")
        state.set("ns", "expired", "no", ttl=1)
        self._expire(state, "ns", "expired")
        state._cleanup()
        with state._lock:
            assert "expired" not in state._store.get("ns", {})
            assert "active" in state._store.get("ns", {})

    def test_cleanup_removes_empty_namespaces(self, state):
        state.set("ns", "k", "v", ttl=1)
        self._expire(state, "ns", "k")
        state._cleanup()
        with state._lock:
            assert "ns" not in state._store


class TestSharedStateSnapshotRestore:
    def test_snapshot_returns_active_entries(self, state):
        state.set("ns", "k", "v")
        snap = state.snapshot("ns")
        assert "k" in snap
        assert snap["k"].value == "v"

    def test_snapshot_excludes_expired_entries(self, state):
        state.set("ns", "active", "yes")
        state.set("ns", "expired", "no", ttl=1)
        with state._lock:
            state._store["ns"]["expired"].expires_at = datetime.now(UTC) - timedelta(seconds=1)
        snap = state.snapshot("ns")
        assert "active" in snap
        assert "expired" not in snap

    def test_snapshot_is_deep_copy(self, state):
        state.set("ns", "k", [1, 2, 3])
        snap = state.snapshot("ns")
        snap["k"].value.append(4)
        assert state.get("ns", "k") == [1, 2, 3]

    def test_restore_replaces_namespace(self, state):
        state.set("ns", "old", "val")
        snap = {"new": StateEntry(value="restored")}
        state.restore("ns", snap)
        assert state.get("ns", "new") == "restored"
        assert state.get("ns", "old") is None

    def test_restore_is_deep_copy(self, state):
        snap = {"k": StateEntry(value=[1, 2])}
        state.restore("ns", snap)
        snap["k"].value.append(3)
        assert state.get("ns", "k") == [1, 2]
