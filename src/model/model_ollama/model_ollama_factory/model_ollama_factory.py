from src.model.model_ollama.model_ollama_type import ModelTypeOllama
from src.model.model_ollama.model_ollama_base import ModelOllamaBase
from src.model.model_ollama.model_ollama_qwen3_5_4b.model_ollama_qwen3_5_4b import ModelOllamaQwen3_5_4B
from src.model.model_ollama.model_ollama_factory.model_ollama_factory_base import ModelOllamaFactoryBase
from src.model.model_ollama.model_ollama_qwen3_5_4b.model_ollama_qwen3_5_4b_config import ModelOllamaQwen3_5_4BConfig


class ModelOllamaFactory(ModelOllamaFactoryBase):
    """Default factory for all models that run on Ollama.
    Each model it creates receives its own config class with that model's default settings.
    The requested ModelTypeOllama member selects which model class is instantiated.
    Supporting a new Ollama model means adding a case here for its member.
    An unknown type raises an error instead of silently returning nothing."""

    def create(self, type: ModelTypeOllama) -> ModelOllamaBase:
        match type:
            case ModelTypeOllama.MODEL_QWEN_3_5_4B:
                return ModelOllamaQwen3_5_4B(ModelOllamaQwen3_5_4BConfig())
            case _:
                raise ValueError(f"Unsupported Ollama model type: {type}")
