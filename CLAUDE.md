# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
make install      # install deps + register pre-commit hooks (uv sync + pre-commit install)
make lint         # ruff check
make format       # ruff check --fix + ruff format
make type         # pyright type check
make test         # pytest with coverage
make check        # lint + type + test (full CI equivalent)
make clean        # remove caches
```

Run a single test file:
```bash
uv run pytest tests/agents/test_manager.py
```

Run a single test by name:
```bash
uv run pytest tests/agents/test_manager.py::TestTTLAgentManager::test_register_agent
```

## Architecture

This project is a multi-agent framework built on top of [camel-ai](https://github.com/camel-ai/camel). The core abstractions layer from bottom to top:

### Core layer (`src/agents/`)

**`model_provider.py`** — thin wrapper around `camel.ModelFactory` that creates `BaseModelBackend` instances for OpenAI-compatible endpoints. Pass a `ModelProvider` instance's output as the `model` argument to any manager.

**`manager.py`** — central piece. `BaseAgentManager` owns a pool of `camel.ChatAgent` instances keyed by `agent_id`. Two concrete implementations:
- `TTLAgentManager` — evicts agents after inactivity (`ttl_seconds`); a background daemon thread runs cleanup every `cleanup_interval` seconds.
- `LRUAgentManager` — evicts the least-recently-used agent when `max_capacity` is reached.

Both managers expose `register_agent()`, `call_agent()` (sync), and `acall_agent()` (async). All mutations are protected by a `threading.RLock`; each `AgentEntry` also has its own `instance_lock` so concurrent calls to the same agent are serialized.

**`bus.py`** — `MessageBus`: pub/sub + point-to-point broker for inter-agent communication. `publish()` is sync-only; `apublish()` fires both sync and async handlers concurrently via `asyncio.gather`. Point-to-point uses the `__direct__:<target_id>` topic convention. `subscribe()` returns an unsubscribe callable.

**`state.py`** — `SharedState`: namespaced key-value store with optional per-key TTL. Supports `snapshot()`/`restore()` for checkpointing. A background daemon thread handles periodic expiry cleanup.

**`skills/base.py`** — `Skill` dataclass (name, description, tools, instruction) and `SkillRegistry` class-level registry. Skills are injected into agents at `register_agent()` time: their `tools` are appended to the agent's tool list, and their `instruction` text is appended to the system message. Use `SkillRegistry.discover("package.name")` for auto-discovery or `SkillRegistry.register()` manually.

### Pattern layer (`src/agents/patterns/`)

All patterns accept an optional `state: SharedState`, `bus: MessageBus`, and `namespace: str`. When provided, they write intermediate and final results to state and publish lifecycle events to the bus.

**`OrchestratorSubAgent`** — two-phase: (1) the orchestrator agent decomposes a task into `SubTask` objects via structured output (`DecompositionResult`); (2) each subtask is dispatched to the assigned sub-agent. Supports `PARALLEL` or `SEQUENTIAL` execution mode, and optional `auto_synthesize` (a third call to the orchestrator). Has both `arun()` (returns `OrchestratorResult`) and `astream()` (async-generator of `SubTaskResult`).

**`GeneratorVerifier`** — iterative refinement loop: generator produces a draft, verifier returns `VerificationResult` (approved + optional feedback). Loops up to `max_iterations`. Returns `GVResult` with final content, approval status, and iteration count.

**`AgentTeam`** — round-robin conversation among a list of `TeamMember`s with a shared transcript. Terminates on `max_turns` or when `termination_check(transcript)` is True. Default termination checks for `"[DONE]"` in the last message — agents must be instructed to emit this.

### Test helpers (`tests/helpers.py`)

`MockManager` is a `BaseAgentManager` subclass that bypasses real `ChatAgent` instances. Use `set_response(agent_id, resp1, resp2, ...)` to queue mock responses; `MockManager.acall_agent()` pops them in order. `make_response(content, parsed)` builds a minimal mock `ChatAgentResponse`.

## Conventions

- Python ≥ 3.12; uses PEP 695 type aliases (`type X = ...`) and `ParamSpec`/`Concatenate`.
- `asyncio_mode = "auto"` in pytest — all `async def test_*` functions run automatically without `@pytest.mark.asyncio`.
- Ruff line length is 100; `S101` (assert) is suppressed in `tests/`.
- Commits follow Conventional Commits (`feat:`, `fix:`, `refactor:`, `test:`, etc.).
- The package source root is `src/`; tests import as `from src.agents.xxx import ...`.
