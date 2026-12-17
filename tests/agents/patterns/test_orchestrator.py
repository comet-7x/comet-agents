"""Tests for src.agents.patterns.orchestrator.OrchestratorSubAgent."""

import pytest

from comet_agents.agents.bus import MessageBus
from comet_agents.agents.patterns.orchestrator import (
    DecompositionResult,
    ExecutionMode,
    OrchestratorSubAgent,
    SubTask,
    SubTaskResult,
)
from comet_agents.agents.state import SharedState
from tests.helpers import MockManager, make_response


@pytest.fixture
def manager():
    return MockManager()


def _decomp_response(subtasks: list[SubTask]):
    return make_response(parsed=DecompositionResult(subtasks=subtasks))


def _two_subtask_decomp():
    return _decomp_response(
        [
            SubTask(task_id="t1", agent_id="sub1", instruction="part 1"),
            SubTask(task_id="t2", agent_id="sub2", instruction="part 2"),
        ]
    )


class TestOrchestratorSubAgentArun:
    async def test_parallel_returns_both_results(self, manager):
        manager.set_response("orc", _two_subtask_decomp())
        manager.set_response("sub1", make_response("r1"))
        manager.set_response("sub2", make_response("r2"))

        orc = OrchestratorSubAgent(manager, "orc", execution_mode=ExecutionMode.PARALLEL)
        result = await orc.arun("task")

        assert len(result.subtask_results) == 2
        assert {r.content for r in result.subtask_results} == {"r1", "r2"}
        assert result.final_content is None

    async def test_sequential_preserves_order(self, manager):
        manager.set_response("orc", _two_subtask_decomp())
        manager.set_response("sub1", make_response("first"))
        manager.set_response("sub2", make_response("second"))

        orc = OrchestratorSubAgent(manager, "orc", execution_mode=ExecutionMode.SEQUENTIAL)
        result = await orc.arun("task")

        assert result.subtask_results[0].content == "first"
        assert result.subtask_results[1].content == "second"

    async def test_auto_synthesize_populates_final_content(self, manager):
        manager.set_response("orc", _two_subtask_decomp())
        manager.set_response("sub1", make_response("r1"))
        manager.set_response("sub2", make_response("r2"))
        manager.set_response("orc", make_response("synthesized"))

        orc = OrchestratorSubAgent(
            manager, "orc", execution_mode=ExecutionMode.PARALLEL, auto_synthesize=True
        )
        result = await orc.arun("task")

        assert result.final_content == "synthesized"

    async def test_no_auto_synthesize_leaves_final_content_none(self, manager):
        manager.set_response("orc", _two_subtask_decomp())
        manager.set_response("sub1", make_response("r1"))
        manager.set_response("sub2", make_response("r2"))

        orc = OrchestratorSubAgent(manager, "orc", auto_synthesize=False)
        result = await orc.arun("task")

        assert result.final_content is None

    async def test_subtask_result_fields(self, manager):
        manager.set_response(
            "orc",
            _decomp_response(
                [
                    SubTask(task_id="task-x", agent_id="sub1", instruction="do it"),
                ]
            ),
        )
        manager.set_response("sub1", make_response("done"))

        orc = OrchestratorSubAgent(manager, "orc")
        result = await orc.arun("task")

        sr = result.subtask_results[0]
        assert isinstance(sr, SubTaskResult)
        assert sr.task_id == "task-x"
        assert sr.agent_id == "sub1"
        assert sr.content == "done"


class TestOrchestratorSubAgentState:
    async def test_stores_subtasks_and_result_in_state(self, manager):
        state = SharedState(cleanup_interval=9999)
        manager.set_response("orc", _two_subtask_decomp())
        manager.set_response("sub1", make_response("r1"))
        manager.set_response("sub2", make_response("r2"))

        orc = OrchestratorSubAgent(manager, "orc", state=state, namespace="ns")
        await orc.arun("task")

        assert state.get("ns", "subtasks") is not None
        assert state.get("ns", "result") is not None

    async def test_does_not_write_state_without_namespace(self, manager):
        state = SharedState(cleanup_interval=9999)
        manager.set_response("orc", _two_subtask_decomp())
        manager.set_response("sub1", make_response("r1"))
        manager.set_response("sub2", make_response("r2"))

        orc = OrchestratorSubAgent(manager, "orc", state=state, namespace=None)
        await orc.arun("task")

        assert state.get_all("ns") == {}


class TestOrchestratorSubAgentBus:
    async def test_publishes_decomposed_and_completed_events(self, manager):
        bus = MessageBus()
        events = []
        bus.subscribe("orc.ns.decomposed", lambda m: events.append(m.topic))
        bus.subscribe("orc.ns.completed", lambda m: events.append(m.topic))

        manager.set_response("orc", _two_subtask_decomp())
        manager.set_response("sub1", make_response("r1"))
        manager.set_response("sub2", make_response("r2"))

        orc = OrchestratorSubAgent(manager, "orc", bus=bus, namespace="ns")
        await orc.arun("task")

        assert "orc.ns.decomposed" in events
        assert "orc.ns.completed" in events

    async def test_publishes_subtask_started_and_completed_events(self, manager):
        bus = MessageBus()
        started = []
        completed = []
        bus.subscribe("orc.ns.subtask.started", lambda m: started.append(m.payload["task_id"]))
        bus.subscribe("orc.ns.subtask.completed", lambda m: completed.append(m.payload["task_id"]))

        manager.set_response("orc", _two_subtask_decomp())
        manager.set_response("sub1", make_response("r1"))
        manager.set_response("sub2", make_response("r2"))

        orc = OrchestratorSubAgent(
            manager, "orc", bus=bus, namespace="ns", execution_mode=ExecutionMode.SEQUENTIAL
        )
        await orc.arun("task")

        assert sorted(started) == ["t1", "t2"]
        assert sorted(completed) == ["t1", "t2"]


class TestOrchestratorSubAgentStream:
    async def test_astream_yields_subtask_results_in_order(self, manager):
        manager.set_response("orc", _two_subtask_decomp())
        manager.set_response("sub1", make_response("r1"))
        manager.set_response("sub2", make_response("r2"))

        orc = OrchestratorSubAgent(manager, "orc", execution_mode=ExecutionMode.SEQUENTIAL)
        results = [item async for item in orc.astream("task")]

        assert len(results) == 2
        assert all(isinstance(r, SubTaskResult) for r in results)
        assert results[0].content == "r1"
        assert results[1].content == "r2"

    async def test_astream_parallel_yields_all_results(self, manager):
        manager.set_response("orc", _two_subtask_decomp())
        manager.set_response("sub1", make_response("r1"))
        manager.set_response("sub2", make_response("r2"))

        orc = OrchestratorSubAgent(manager, "orc", execution_mode=ExecutionMode.PARALLEL)
        results = [item async for item in orc.astream("task")]

        assert len(results) == 2
        assert {r.content for r in results} == {"r1", "r2"}


class TestOrchestratorSubAgentErrors:
    async def test_decompose_raises_on_invalid_parsed_type(self, manager):
        manager.set_response("orc", make_response(parsed="not a DecompositionResult"))
        orc = OrchestratorSubAgent(manager, "orc")
        with pytest.raises(ValueError, match="DecompositionResult"):
            await orc.arun("task")

    async def test_assert_not_streaming_raises_for_async_generator(self):
        async def gen():
            yield "x"

        with pytest.raises(TypeError, match="non-streaming"):
            OrchestratorSubAgent._assert_not_streaming(gen())

    def test_run_sync_wrapper(self, manager):
        manager.set_response("orc", _two_subtask_decomp())
        manager.set_response("sub1", make_response("r1"))
        manager.set_response("sub2", make_response("r2"))

        orc = OrchestratorSubAgent(manager, "orc")
        result = orc.run("task")
        assert len(result.subtask_results) == 2
