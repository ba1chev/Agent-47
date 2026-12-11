from enum import Enum
from src.model.model_type import ModelType


class ModelTypeOllama(ModelType, Enum):
    """Lists the models that can be created through the Ollama provider.
    Each member maps to one concrete subclass of ModelOllamaBase.
    Being a subclass of ModelType, its values tell the top level factory to use the Ollama factory.
    Adding a new Ollama model means adding a member here, a model class, a config class and a factory case.
    The numeric values carry no meaning of their own and only need to be unique."""

    MODEL_QWEN_3_5_4B = 0
