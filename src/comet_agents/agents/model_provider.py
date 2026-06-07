import logging

from camel.models import ModelFactory
from camel.models.base_model import BaseModelBackend
from camel.types import ModelPlatformType

logger = logging.getLogger(__name__)


class ModelProvider:
    def __init__(self):
        self._factory = ModelFactory()

    def create_model(
        self,
        model_name: str,
        url: str,
        api_key: str,
        model_config_dict: dict | None = None,
        **kwargs,
    ) -> BaseModelBackend:
        if model_config_dict is None:
            logger.warning("No model config dict provided, using default config.")
            model_config_dict = {"temperature": 0.1, "stream": False}

        return self._factory.create(
            model_platform=ModelPlatformType.OPENAI_COMPATIBLE_MODEL,
            model_type=model_name,
            url=url,
            api_key=api_key,
            model_config_dict=model_config_dict,
            **kwargs,
        )
