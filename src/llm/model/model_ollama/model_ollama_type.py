from enum import Enum
from src.llm.model.model_type import ModelType


class ModelTypeOllama(ModelType, Enum):
    """Lists the models that can be created through the Ollama provider.
    Each member maps to one concrete subclass of ModelOllamaBase.
    Being a subclass of ModelType, its values tell the top level factory to use the Ollama factory.
    Adding a new Ollama model means adding a member here, a model class, a config class and a factory case.
    Each value is the exact model ID the provider expects, so model classes never repeat it as a string."""

    MODEL_QWEN_3_5_4B = "qwen3.5:4b"
    MODEL_QWEN_3_5_9B = "qwen3.5:9b"
    MODEL_QWEN_3_1_7B = "qwen3:1.7b"
    MODEL_QWEN_3_14B = "qwen3:14b"
    MODEL_QWEN_3_VL_8B_THINKING = "qwen3-vl:8b-thinking"
    MODEL_QWEN_3_EMBEDDING_0_6B = "qwen3-embedding:0.6b"
