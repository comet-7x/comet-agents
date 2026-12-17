"""Tests for src.agents.patterns.team.AgentTeam."""

import pytest

from comet_agents.agents.bus import MessageBus
from comet_agents.agents.patterns.team import AgentTeam, TeamMember, TeamMessage
from comet_agents.agents.state import SharedState
from tests.helpers import MockManager, make_response


@pytest.fixture
def manager():
    return MockManager()


def _resp(content: str):
    return make_response(content)


class TestAgentTeamInit:
    def test_raises_with_empty_members(self, manager):
        with pytest.raises(ValueError, match="at least one member"):
            AgentTeam(manager, members=[])


class TestAgentTeamTermination:
    async def test_terminates_on_done_keyword(self, manager):
        manager.set_response("a1", _resp("hello"), _resp("done [DONE]"))
        manager.set_response("a2", _resp("ok"))
        members = [TeamMember("a1", "r1"), TeamMember("a2", "r2")]
        team = AgentTeam(manager, members, max_turns=10)
        result = await team.arun("task")

        assert result.converged is True
        assert "[DONE]" in result.messages[-1].content

    async def test_terminates_after_max_turns_when_no_done(self, manager):
        for _ in range(10):
            manager.set_response("a1", _resp("still going"))
        for _ in range(10):
            manager.set_response("a2", _resp("still going"))
        members = [TeamMember("a1", "r1"), TeamMember("a2", "r2")]
        team = AgentTeam(manager, members, max_turns=4)
        result = await team.arun("task")

        assert result.converged is False
        assert result.turns == 4

    async def test_single_turn_terminates_immediately(self, manager):
        manager.set_response("a1", _resp("[DONE]"))
        members = [TeamMember("a1", "r1")]
        team = AgentTeam(manager, members, max_turns=5)
        result = await team.arun("task")

        assert result.converged is True
        assert result.turns == 1

    async def test_custom_termination_check(self, manager):
        manager.set_response("a1", _resp("STOP here"))

        def check(messages):
            return bool(messages) and "STOP" in messages[-1].content

        members = [TeamMember("a1", "r1")]
        team = AgentTeam(manager, members, max_turns=10, termination_check=check)
        result = await team.arun("task")

        assert result.converged is True
        assert result.turns == 1


class TestAgentTeamRoundRobin:
    async def test_agents_called_in_round_robin_order(self, manager):
        manager.set_response("a1", _resp("a1 turn 1"), _resp("a1 turn 2 [DONE]"))
        manager.set_response("a2", _resp("a2 turn 1"))
        members = [TeamMember("a1", "r1"), TeamMember("a2", "r2")]
        team = AgentTeam(manager, members, max_turns=10)
        result = await team.arun("task")

        ids = [m.agent_id for m in result.messages]
        assert ids == ["a1", "a2", "a1"]

    async def test_single_member_loops_on_itself(self, manager):
        manager.set_response("a1", _resp("turn 1"), _resp("turn 2 [DONE]"))
        members = [TeamMember("a1", "solo")]
        team = AgentTeam(manager, members, max_turns=10)
        result = await team.arun("task")

        assert all(m.agent_id == "a1" for m in result.messages)
        assert result.turns == 2

    async def test_team_message_fields(self, manager):
        manager.set_response("a1", _resp("hello [DONE]"))
        members = [TeamMember("a1", "assistant")]
        team = AgentTeam(manager, members, max_turns=5)
        result = await team.arun("task")

        msg = result.messages[0]
        assert isinstance(msg, TeamMessage)
        assert msg.agent_id == "a1"
        assert msg.role == "assistant"
        assert msg.content == "hello [DONE]"


class TestAgentTeamStateAndBus:
    async def test_stores_transcript_and_result_in_state(self, manager):
        state = SharedState(cleanup_interval=9999)
        manager.set_response("a1", _resp("done [DONE]"))
        members = [TeamMember("a1", "r1")]
        team = AgentTeam(manager, members, max_turns=5, state=state, namespace="ns")
        await team.arun("task")

        assert state.get("ns", "transcript") is not None
        assert state.get("ns", "result") is not None

    async def test_publishes_turn_and_completed_events(self, manager):
        bus = MessageBus()
        turn_payloads = []
        completed = []
        bus.subscribe("team.ns.turn", lambda m: turn_payloads.append(m.payload))
        bus.subscribe("team.ns.completed", lambda m: completed.append(m.payload))

        manager.set_response("a1", _resp("reply [DONE]"))
        members = [TeamMember("a1", "r1")]
        team = AgentTeam(manager, members, max_turns=5, bus=bus, namespace="ns")
        await team.arun("task")

        assert len(turn_payloads) == 1
        assert turn_payloads[0]["agent_id"] == "a1"
        assert turn_payloads[0]["turn"] == 1
        assert len(completed) == 1

    async def test_state_updates_each_turn(self, manager):
        state = SharedState(cleanup_interval=9999)
        manager.set_response("a1", _resp("1"), _resp("2 [DONE]"))
        members = [TeamMember("a1", "r1")]
        team = AgentTeam(manager, members, max_turns=5, state=state, namespace="ns")
        await team.arun("task")

        transcript = state.get("ns", "transcript")
        assert len(transcript) == 2


class TestAgentTeamRunSync:
    def test_run_sync_wrapper(self, manager):
        manager.set_response("a1", _resp("[DONE]"))
        members = [TeamMember("a1", "r1")]
        team = AgentTeam(manager, members, max_turns=5)
        result = team.run("task")
        assert result.converged is True

    def test_assert_not_streaming_raises_for_async_generator(self):
        async def gen():
            yield "x"

        with pytest.raises(TypeError, match="non-streaming"):
            AgentTeam._assert_not_streaming(gen())
