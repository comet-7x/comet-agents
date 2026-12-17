import contextlib
import inspect
import logging
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Generator
from typing import Any

from camel.models import ModelFactory
from camel.models.base_model import BaseModelBackend
from camel.types import ModelPlatformType
from openai import AsyncStream, Stream
from openai.types.chat import ChatCompletion

logger = logging.getLogger(__name__)


class _VLLMReasoningWrapper(BaseModelBackend):
    """Normalizes vLLM >= v0.8.3 'reasoning' delta field to 'reasoning_content'.

    vLLM renamed the thinking delta field from 'reasoning_content' to 'reasoning'
    in v0.8.3. camel-ai's ChatAgent only reads 'reasoning_content', so without
    this wrapper the thinking content is silently dropped during streaming.

    Inherits from BaseModelBackend so that camel-ai's isinstance check in
    ChatAgent._resolve_models() passes. All state and attribute access is
    delegated to the wrapped model via __getattr__; BaseModelBackend.__init__
    is intentionally skipped because run() and arun() are fully overridden and
    never fall through to the parent's logging/tracing infrastructure.
    """

    def __init__(self, model: BaseModelBackend) -> None:
        # Use object.__setattr__ to bypass any __setattr__ in the MRO and
        # place _model directly into the instance dict before __getattr__
        # could ever be triggered (which would cause infinite recursion).
        object.__setattr__(self, "_model", model)

    def __getattr__(self, name: str) -> Any:
        # Delegate all attribute lookups not found on this instance to the
        # wrapped model (covers model_type, model_config_dict, token_limit, …).
        return getattr(self._model, name)

    # --- Abstract members required by BaseModelBackend ---

    @property
    def token_counter(self):
        return self._model.token_counter

    def _run(self, *args, **kwargs):
        # Only here to satisfy the ABC; never called because run() is overridden.
        return self._model._run(*args, **kwargs)

    async def _arun(self, *args, **kwargs):
        # Only here to satisfy the ABC; never called because arun() is overridden.
        return await self._model._arun(*args, **kwargs)

    # --- Public API: delegate to inner model, then patch the stream ---

    def run(self, messages, response_format=None, tools=None):  # type: ignore[override]
        result = self._model.run(messages, response_format, tools)
        # camel-ai wraps Stream in _SyncStreamWrapper (has __next__ but is not
        # a Stream or generator), so we check for __next__ to detect any
        # streaming response type, excluding the ChatCompletion non-streaming case.
        if (
            isinstance(result, Stream)
            or inspect.isgenerator(result)
            or (hasattr(result, "__next__") and not isinstance(result, ChatCompletion))
        ):
            return self._patch_sync(result)
        return result

    async def arun(self, messages, response_format=None, tools=None):  # type: ignore[override]
        result = await self._model.arun(messages, response_format, tools)
        if (
            isinstance(result, AsyncStream)
            or inspect.isasyncgen(result)
            or (hasattr(result, "__anext__") and not isinstance(result, ChatCompletion))
        ):
            return self._patch_async(result)
        return result

    # --- Stream patching ---

    @staticmethod
    def _patch_chunk(chunk: Any) -> Any:
        for choice in chunk.choices:
            delta = choice.delta
            if getattr(delta, "reasoning", None) and not getattr(delta, "reasoning_content", None):
                with contextlib.suppress(Exception):
                    object.__setattr__(delta, "reasoning_content", delta.reasoning)
        return chunk

    @staticmethod
    def _patch_sync(stream) -> Generator[Any, None, None]:
        for chunk in stream:
            yield _VLLMReasoningWrapper._patch_chunk(chunk)

    @staticmethod
    async def _patch_async(stream) -> AsyncGenerator[Any, None]:
        async for chunk in stream:
            yield _VLLMReasoningWrapper._patch_chunk(chunk)


class BaseModelProvider(ABC):
    def __init__(self) -> None:
        self._factory = ModelFactory()

    def _build_model(
        self,
        model_name: str,
        url: str,
        api_key: str,
        model_config_dict: dict | None,
        **kwargs,
    ) -> BaseModelBackend:
        if model_config_dict is None:
            logger.warning("No model_config_dict provided, using default config.")
            model_config_dict = {"temperature": 0.1, "stream": False}
        return self._factory.create(
            model_platform=ModelPlatformType.OPENAI_COMPATIBLE_MODEL,
            model_type=model_name,
            url=url,
            api_key=api_key,
            model_config_dict=model_config_dict,
            **kwargs,
        )

    @abstractmethod
    def create_model(
        self,
        model_name: str,
        url: str,
        api_key: str,
        model_config_dict: dict | None = None,
        **kwargs,
    ) -> BaseModelBackend: ...


class ModelProvider(BaseModelProvider):
    """Creates standard OpenAI-compatible model backends."""

    def create_model(
        self,
        model_name: str,
        url: str,
        api_key: str,
        model_config_dict: dict | None = None,
        **kwargs,
    ) -> BaseModelBackend:
        return self._build_model(model_name, url, api_key, model_config_dict, **kwargs)


class VLLMModelProvider(BaseModelProvider):
    """Creates model backends for vLLM-served models (>= v0.8.3).

    Wraps the backend with _VLLMReasoningWrapper to normalize the 'reasoning'
    delta field to the 'reasoning_content' field expected by camel-ai's ChatAgent.
    """

    def create_model(
        self,
        model_name: str,
        url: str,
        api_key: str,
        model_config_dict: dict | None = None,
        **kwargs,
    ) -> BaseModelBackend:
        model = self._build_model(model_name, url, api_key, model_config_dict, **kwargs)
        return _VLLMReasoningWrapper(model)
