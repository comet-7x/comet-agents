import asyncio
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from enum import Enum

from pydantic import BaseModel

from ..bus import MessageBus
from ..manager import BaseAgentManager
from ..state import SharedState


class SubTask(BaseModel):
    task_id: str
    agent_id: str
    instruction: str


class DecompositionResult(BaseModel):
    subtasks: list[SubTask]


class ExecutionMode(Enum):
    PARALLEL = "parallel"
    SEQUENTIAL = "sequential"


@dataclass
class SubTaskResult:
    task_id: str
    agent_id: str
    content: str


@dataclass
class OrchestratorResult:
    subtask_results: list[SubTaskResult]
    final_content: str | None = field(default=None)


class OrchestratorSubAgent:
    """
    Orchestrator decomposes a task into subtasks via structured output, dispatches
    each subtask to the assigned SubAgent, then optionally synthesizes all results.

    The orchestrator agent must be registered with a system message that instructs
    it to return JSON matching DecompositionResult (and optionally a synthesis
    prompt for the second call).
    """

    def __init__(
        self,
        manager: BaseAgentManager,
        orchestrator_id: str,
        execution_mode: ExecutionMode = ExecutionMode.PARALLEL,
        auto_synthesize: bool = False,
        state: SharedState | None = None,
        bus: MessageBus | None = None,
        namespace: str | None = None,
    ):
        self._manager = manager
        self._orchestrator_id = orchestrator_id
        self._execution_mode = execution_mode
        self._auto_synthesize = auto_synthesize
        self._state = state
        self._bus = bus
        self._namespace = namespace

    async def arun(self, task: str) -> OrchestratorResult:
        subtasks = await self._decompose(task)

        if self._state and self._namespace:
            self._state.set(
                self._namespace,
                "subtasks",
                [s.model_dump() for s in subtasks],
            )
        if self._bus and self._namespace:
            await self._bus.apublish(
                f"orc.{self._namespace}.decomposed",
                {"subtasks": [s.model_dump() for s in subtasks]},
            )

        if self._execution_mode is ExecutionMode.PARALLEL:
            results = await self._execute_parallel(subtasks)
        else:
            results = await self._execute_sequential(subtasks)

        final_content: str | None = None
        if self._auto_synthesize:
            final_content = await self._synthesize(task, results)

        result = OrchestratorResult(subtask_results=results, final_content=final_content)

        if self._state and self._namespace:
            self._state.set(self._namespace, "result", result)
        if self._bus and self._namespace:
            await self._bus.apublish(f"orc.{self._namespace}.completed", result)

        return result

    async def astream(self, task: str) -> AsyncGenerator[SubTaskResult, None]:
        """
        Stream subtask results as they complete (parallel: completion order;
        sequential: input order). SharedState and MessageBus behave identically
        to arun(). Synthesis and the final orc.completed event are published
        after the last SubTaskResult is yielded.

        Note: if the caller breaks out of the async-for loop early, post-stream
        work (synthesis, state write, completed event) will NOT execute.
        """
        subtasks = await self._decompose(task)

        if self._state and self._namespace:
            self._state.set(
                self._namespace,
                "subtasks",
                [s.model_dump() for s in subtasks],
            )
        if self._bus and self._namespace:
            await self._bus.apublish(
                f"orc.{self._namespace}.decomposed",
                {"subtasks": [s.model_dump() for s in subtasks]},
            )

        results: list[SubTaskResult] = []
        stream = (
            self._stream_parallel(subtasks)
            if self._execution_mode is ExecutionMode.PARALLEL
            else self._stream_sequential(subtasks)
        )
        async for result in stream:
            results.append(result)
            yield result

        final_content: str | None = None
        if self._auto_synthesize:
            final_content = await self._synthesize(task, results)

        orchestrator_result = OrchestratorResult(
            subtask_results=results, final_content=final_content
        )
        if self._state and self._namespace:
            self._state.set(self._namespace, "result", orchestrator_result)
        if self._bus and self._namespace:
            await self._bus.apublish(f"orc.{self._namespace}.completed", orchestrator_result)

    def run(self, task: str) -> OrchestratorResult:
        return asyncio.run(self.arun(task))

    async def _decompose(self, task: str) -> list[SubTask]:
        response = await self._manager.acall_agent(
            self._orchestrator_id, task, response_format=DecompositionResult
        )
        self._assert_not_streaming(response)
        parsed = response.msgs[0].parsed  # type: ignore[union-attr]
        if not isinstance(parsed, DecompositionResult):
            raise ValueError(
                "Orchestrator did not return a valid DecompositionResult. "
                "Check the orchestrator's system message."
            )
        return parsed.subtasks

    async def _execute_subtask(self, subtask: SubTask) -> SubTaskResult:
        if self._bus and self._namespace:
            await self._bus.apublish(
                f"orc.{self._namespace}.subtask.started",
                {"task_id": subtask.task_id, "agent_id": subtask.agent_id},
            )

        response = await self._manager.acall_agent(subtask.agent_id, subtask.instruction)
        self._assert_not_streaming(response)
        content = response.msgs[0].content  # type: ignore[union-attr]

        result = SubTaskResult(
            task_id=subtask.task_id,
            agent_id=subtask.agent_id,
            content=content,
        )

        if self._state and self._namespace:
            self._state.set(self._namespace, f"result.{subtask.task_id}", content)
        if self._bus and self._namespace:
            await self._bus.apublish(
                f"orc.{self._namespace}.subtask.completed",
                {"task_id": subtask.task_id, "content": content},
            )

        return result

    async def _execute_parallel(self, subtasks: list[SubTask]) -> list[SubTaskResult]:
        # gather preserves input order — used by arun()
        return list(await asyncio.gather(*[self._execute_subtask(s) for s in subtasks]))

    async def _execute_sequential(self, subtasks: list[SubTask]) -> list[SubTaskResult]:
        results = []
        for subtask in subtasks:
            results.append(await self._execute_subtask(subtask))
        return results

    async def _stream_parallel(
        self, subtasks: list[SubTask]
    ) -> AsyncGenerator[SubTaskResult, None]:
        # as_completed yields in completion order — used by astream()
        tasks = [asyncio.create_task(self._execute_subtask(s)) for s in subtasks]
        for future in asyncio.as_completed(tasks):
            yield await future

    async def _stream_sequential(
        self, subtasks: list[SubTask]
    ) -> AsyncGenerator[SubTaskResult, None]:
        for subtask in subtasks:
            yield await self._execute_subtask(subtask)

    async def _synthesize(self, task: str, results: list[SubTaskResult]) -> str:
        parts = [f"Original Task: {task}\n\nResults of each subtask:"]
        for r in results:
            parts.append(f"[{r.task_id}] (agent: {r.agent_id})\n{r.content}")
        parts.append("Please synthesize the above results to generate the final answer.")
        synthesis_message = "\n\n".join(parts)

        response = await self._manager.acall_agent(self._orchestrator_id, synthesis_message)
        self._assert_not_streaming(response)
        return response.msgs[0].content  # type: ignore[union-attr]

    @staticmethod
    def _assert_not_streaming(response: object) -> None:
        if isinstance(response, AsyncGenerator):
            raise TypeError(
                "OrchestratorSubAgent requires non-streaming agents. "
                "Set stream=False in model_config_dict."
            )
