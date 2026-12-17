"""Tests for src.agents.patterns.generator_verifier.GeneratorVerifier."""

import pytest

from comet_agents.agents.bus import MessageBus
from comet_agents.agents.patterns.generator_verifier import (
    GeneratorVerifier,
    GVResult,
    VerificationResult,
)
from comet_agents.agents.state import SharedState
from tests.helpers import MockManager, make_response


@pytest.fixture
def manager():
    return MockManager()


def _gen_resp(content: str):
    return make_response(content=content)


def _ver_resp(approved: bool, feedback: str | None = None):
    return make_response(parsed=VerificationResult(approved=approved, feedback=feedback))


class TestGeneratorVerifierApproval:
    async def test_approved_on_first_iteration(self, manager):
        manager.set_response("gen", _gen_resp("first draft"))
        manager.set_response("ver", _ver_resp(approved=True))

        gv = GeneratorVerifier(manager, "gen", "ver", max_iterations=3)
        result = await gv.arun("write something")

        assert result.approved is True
        assert result.iterations == 1
        assert result.final_content == "first draft"

    async def test_rejected_then_approved(self, manager):
        manager.set_response("gen", _gen_resp("bad draft"), _gen_resp("good draft"))
        manager.set_response("ver", _ver_resp(False, "needs work"), _ver_resp(True))

        gv = GeneratorVerifier(manager, "gen", "ver", max_iterations=3)
        result = await gv.arun("task")

        assert result.approved is True
        assert result.iterations == 2
        assert result.final_content == "good draft"

    async def test_returns_unapproved_after_max_iterations(self, manager):
        for _ in range(3):
            manager.set_response("gen", _gen_resp("draft"))
        for _ in range(3):
            manager.set_response("ver", _ver_resp(False, "still bad"))

        gv = GeneratorVerifier(manager, "gen", "ver", max_iterations=3)
        result = await gv.arun("task")

        assert result.approved is False
        assert result.iterations == 3

    async def test_result_type_is_gvresult(self, manager):
        manager.set_response("gen", _gen_resp("content"))
        manager.set_response("ver", _ver_resp(True))

        gv = GeneratorVerifier(manager, "gen", "ver")
        result = await gv.arun("task")
        assert isinstance(result, GVResult)

    async def test_max_iterations_one(self, manager):
        manager.set_response("gen", _gen_resp("draft"))
        manager.set_response("ver", _ver_resp(False, "nope"))

        gv = GeneratorVerifier(manager, "gen", "ver", max_iterations=1)
        result = await gv.arun("task")

        assert result.approved is False
        assert result.iterations == 1


class TestGeneratorVerifierStateAndBus:
    async def test_stores_draft_and_result_in_state(self, manager):
        state = SharedState(cleanup_interval=9999)
        manager.set_response("gen", _gen_resp("my draft"))
        manager.set_response("ver", _ver_resp(True))

        gv = GeneratorVerifier(manager, "gen", "ver", state=state, namespace="gv_ns")
        await gv.arun("task")

        assert state.get("gv_ns", "draft") == "my draft"
        assert state.get("gv_ns", "result") is not None

    async def test_does_not_write_state_without_namespace(self, manager):
        state = SharedState(cleanup_interval=9999)
        manager.set_response("gen", _gen_resp("draft"))
        manager.set_response("ver", _ver_resp(True))

        gv = GeneratorVerifier(manager, "gen", "ver", state=state, namespace=None)
        await gv.arun("task")

        assert state.get_all("gv_ns") == {}

    async def test_publishes_generated_and_completed_events(self, manager):
        bus = MessageBus()
        generated = []
        completed = []
        bus.subscribe("gv.ns.generated", lambda m: generated.append(m.payload))
        bus.subscribe("gv.ns.completed", lambda m: completed.append(m.payload))

        manager.set_response("gen", _gen_resp("draft"))
        manager.set_response("ver", _ver_resp(True))

        gv = GeneratorVerifier(manager, "gen", "ver", bus=bus, namespace="ns")
        await gv.arun("task")

        assert len(generated) == 1
        assert generated[0]["draft"] == "draft"
        assert len(completed) == 1

    async def test_publishes_rejected_event_on_rejection(self, manager):
        bus = MessageBus()
        rejected = []
        bus.subscribe("gv.ns.rejected", lambda m: rejected.append(m.payload))

        manager.set_response("gen", _gen_resp("bad"), _gen_resp("good"))
        manager.set_response("ver", _ver_resp(False, "fix this"), _ver_resp(True))

        gv = GeneratorVerifier(manager, "gen", "ver", bus=bus, namespace="ns")
        await gv.arun("task")

        assert len(rejected) == 1
        assert rejected[0]["feedback"] == "fix this"

    async def test_does_not_publish_rejected_event_on_approval(self, manager):
        bus = MessageBus()
        rejected = []
        bus.subscribe("gv.ns.rejected", lambda m: rejected.append(m))

        manager.set_response("gen", _gen_resp("great"))
        manager.set_response("ver", _ver_resp(True))

        gv = GeneratorVerifier(manager, "gen", "ver", bus=bus, namespace="ns")
        await gv.arun("task")

        assert rejected == []


class TestGeneratorVerifierErrors:
    async def test_call_verifier_raises_on_invalid_parsed(self, manager):
        manager.set_response("gen", _gen_resp("draft"))
        manager.set_response("ver", make_response(parsed="not a VerificationResult"))

        gv = GeneratorVerifier(manager, "gen", "ver")
        with pytest.raises(ValueError, match="VerificationResult"):
            await gv.arun("task")

    def test_assert_not_streaming_raises_for_async_generator(self):
        async def gen():
            yield "x"

        with pytest.raises(TypeError, match="non-streaming"):
            GeneratorVerifier._assert_not_streaming(gen())

    def test_run_sync_wrapper(self, manager):
        manager.set_response("gen", _gen_resp("content"))
        manager.set_response("ver", _ver_resp(True))

        gv = GeneratorVerifier(manager, "gen", "ver")
        result = gv.run("task")
        assert result.approved is True
