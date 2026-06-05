"""Shared test utilities for pattern and manager tests."""

import threading
from unittest.mock import MagicMock

from comet_agents.agents.manager import AgentEntry, BaseAgentManager


def make_response(content: str = "response", parsed=None):
    """Return a minimal mock ChatAgentResponse with msgs[0].content / .parsed set."""
    msg = MagicMock()
    msg.content = content
    msg.parsed = parsed
    resp = MagicMock()
    resp.msgs = [msg]
    return resp


class MockManager(BaseAgentManager):
    """Concrete BaseAgentManager whose acall_agent returns pre-configured responses.

    Use set_response(agent_id, resp1, resp2, ...) to queue responses.
    Each acall_agent call pops the next queued response.
    """

    def __init__(self):
        self.model = MagicMock()
        self._lock = threading.RLock()
        self._queues: dict[str, list] = {}

    def register_agent(self, agent_id, system_message=None, **_kwargs):
        pass

    def get_agent_entry(self, agent_id) -> AgentEntry:
        raise KeyError(f"Agent {agent_id} not found")

    def delete_agent(self, agent_id) -> bool:
        return True

    def list_agent_ids(self) -> list[str]:
        return list(self._queues.keys())

    def set_response(self, agent_id: str, *responses):
        """Queue responses for an agent; consumed in order on each acall_agent call."""
        self._queues.setdefault(agent_id, []).extend(responses)

    async def acall_agent(self, agent_id, message, response_format=None):
        queue = self._queues.get(agent_id, [])
        if not queue:
            raise RuntimeError(f"No mock response for agent '{agent_id}'")
        return queue.pop(0)
