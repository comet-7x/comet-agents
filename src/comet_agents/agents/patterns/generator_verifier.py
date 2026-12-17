import asyncio
from collections.abc import AsyncGenerator
from dataclasses import dataclass

from pydantic import BaseModel

from ..bus import MessageBus
from ..manager import BaseAgentManager
from ..state import SharedState


class VerificationResult(BaseModel):
    approved: bool
    feedback: str | None = None


@dataclass
class GVResult:
    final_content: str
    approved: bool
    iterations: int


class GeneratorVerifier:
    """
    Two-agent loop: Generator produces content, Verifier approves or rejects it.
    The Verifier must be registered with a system message that instructs it to
    return JSON matching VerificationResult (approved + optional feedback).
    """

    def __init__(
        self,
        manager: BaseAgentManager,
        generator_id: str,
        verifier_id: str,
        max_iterations: int = 3,
        state: SharedState | None = None,
        bus: MessageBus | None = None,
        namespace: str | None = None,
    ):
        self._manager = manager
        self._generator_id = generator_id
        self._verifier_id = verifier_id
        self._max_iterations = max_iterations
        self._state = state
        self._bus = bus
        self._namespace = namespace

    async def arun(self, task: str) -> GVResult:
        draft = ""
        feedback: str | None = None

        for iteration in range(1, self._max_iterations + 1):
            generator_message = (
                task
                if feedback is None
                else (
                    f"Original Task: {task}\n\n"
                    f"Previous Content:\n{draft}\n\n"
                    f"Feedback for Improvement:\n{feedback}"
                )
            )

            draft = await self._call_generator(generator_message)

            if self._state and self._namespace:
                self._state.set(self._namespace, "draft", draft)
            if self._bus and self._namespace:
                await self._bus.apublish(
                    f"gv.{self._namespace}.generated",
                    {"draft": draft, "iteration": iteration},
                )

            verification = await self._call_verifier(draft)

            if verification.approved:
                return await self._finish(draft, approved=True, iterations=iteration)

            feedback = verification.feedback
            if self._bus and self._namespace:
                await self._bus.apublish(
                    f"gv.{self._namespace}.rejected",
                    {"feedback": feedback, "iteration": iteration},
                )

        return await self._finish(draft, approved=False, iterations=self._max_iterations)

    def run(self, task: str) -> GVResult:
        return asyncio.run(self.arun(task))

    async def _call_generator(self, message: str) -> str:
        response = await self._manager.acall_agent(self._generator_id, message)
        self._assert_not_streaming(response)
        return response.msgs[0].content  # type: ignore[union-attr]

    async def _call_verifier(self, draft: str) -> VerificationResult:
        response = await self._manager.acall_agent(
            self._verifier_id, draft, response_format=VerificationResult
        )
        self._assert_not_streaming(response)
        parsed = response.msgs[0].parsed  # type: ignore[union-attr]
        if not isinstance(parsed, VerificationResult):
            raise ValueError(
                "Verifier did not return a valid VerificationResult. "
                "Check the verifier's system message."
            )
        return parsed

    async def _finish(self, draft: str, *, approved: bool, iterations: int) -> GVResult:
        result = GVResult(final_content=draft, approved=approved, iterations=iterations)
        if self._state and self._namespace:
            self._state.set(self._namespace, "result", result)
        if self._bus and self._namespace:
            await self._bus.apublish(f"gv.{self._namespace}.completed", result)
        return result

    @staticmethod
    def _assert_not_streaming(response: object) -> None:
        if isinstance(response, AsyncGenerator):
            raise TypeError(
                "GeneratorVerifier requires non-streaming agents. "
                "Set stream=False in model_config_dict."
            )
