import asyncio
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass

from ..bus import MessageBus
from ..manager import BaseAgentManager
from ..state import SharedState


@dataclass
class TeamMember:
    agent_id: str
    role: str


@dataclass
class TeamMessage:
    role: str
    agent_id: str
    content: str


type TerminationCheck = Callable[[list[TeamMessage]], bool]


@dataclass
class TeamResult:
    messages: list[TeamMessage]
    turns: int
    converged: bool  # True = termination_check triggered; False = max_turns reached


def _done_keyword_check(messages: list[TeamMessage]) -> bool:
    """Default termination: last message contains [DONE]."""
    return bool(messages) and "[DONE]" in messages[-1].content


class AgentTeam:
    """
    Round-robin multi-agent conversation with a shared transcript.

    Each agent receives the full conversation history on every turn.
    Terminates when max_turns is reached or termination_check returns True.

    Default termination_check detects "[DONE]" in the last message — agents
    must be instructed via their system_message to output [DONE] when finished.
    """

    def __init__(
        self,
        manager: BaseAgentManager,
        members: list[TeamMember],
        max_turns: int = 10,
        termination_check: TerminationCheck = _done_keyword_check,
        state: SharedState | None = None,
        bus: MessageBus | None = None,
        namespace: str | None = None,
    ):
        if not members:
            raise ValueError("AgentTeam requires at least one member.")
        self._manager = manager
        self._members = members
        self._max_turns = max_turns
        self._termination_check = termination_check
        self._state = state
        self._bus = bus
        self._namespace = namespace

    async def arun(self, task: str) -> TeamResult:
        transcript: list[TeamMessage] = []

        for turn in range(self._max_turns):
            member = self._members[turn % len(self._members)]
            message = self._build_message(task, transcript, member)

            response = await self._manager.acall_agent(member.agent_id, message)
            self._assert_not_streaming(response)
            content = response.msgs[0].content  # type: ignore[union-attr]

            team_message = TeamMessage(role=member.role, agent_id=member.agent_id, content=content)
            transcript.append(team_message)

            if self._state and self._namespace:
                self._state.set(self._namespace, "transcript", list(transcript))
            if self._bus and self._namespace:
                await self._bus.apublish(
                    f"team.{self._namespace}.turn",
                    {
                        "role": member.role,
                        "agent_id": member.agent_id,
                        "content": content,
                        "turn": turn + 1,
                    },
                )

            if self._termination_check(transcript):
                return await self._finish(transcript, turns=turn + 1, converged=True)

        return await self._finish(transcript, turns=self._max_turns, converged=False)

    def run(self, task: str) -> TeamResult:
        return asyncio.run(self.arun(task))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_message(self, task: str, transcript: list[TeamMessage], member: TeamMember) -> str:
        if not transcript:
            return f"Task: {task}\n\nIt is now your turn ({member.role}) to start the dialogue."
        history = self._format_transcript(transcript)
        return (
            f"Task: {task}\n\n"
            f"[Chat History]\n{history}\n\n"
            f"It is now your turn ({member.role}) to continue the dialogue."
        )

    @staticmethod
    def _format_transcript(transcript: list[TeamMessage]) -> str:
        return "\n".join(f"{msg.role}: {msg.content}" for msg in transcript)

    async def _finish(
        self, transcript: list[TeamMessage], *, turns: int, converged: bool
    ) -> TeamResult:
        result = TeamResult(messages=transcript, turns=turns, converged=converged)
        if self._state and self._namespace:
            self._state.set(self._namespace, "result", result)
        if self._bus and self._namespace:
            await self._bus.apublish(f"team.{self._namespace}.completed", result)
        return result

    @staticmethod
    def _assert_not_streaming(response: object) -> None:
        if isinstance(response, AsyncGenerator):
            raise TypeError(
                "AgentTeam requires non-streaming agents. Set stream=False in model_config_dict."
            )
