from src.llm.model.model_ollama.model_ollama_type import ModelTypeOllama
from src.llm.model.model_ollama.model_ollama_base import ModelOllamaBase
from src.llm.model.model_ollama.model_ollama_qwen3_14b.model_ollama_qwen3_14b import ModelOllamaQwen3_14B
from src.llm.model.model_ollama.model_ollama_factory.model_ollama_factory_base import ModelOllamaFactoryBase
from src.llm.model.model_ollama.model_ollama_qwen3_5_4b.model_ollama_qwen3_5_4b import ModelOllamaQwen3_5_4B
from src.llm.model.model_ollama.model_ollama_qwen3_5_9b.model_ollama_qwen3_5_9b import ModelOllamaQwen3_5_9B
from src.llm.model.model_ollama.model_ollama_qwen3_1_7b.model_ollama_qwen3_1_7b import ModelOllamaQwen3_1_7B
from src.llm.model.model_ollama.model_ollama_qwen3_14b.model_ollama_qwen3_14b_config import ModelOllamaQwen3_14BConfig
from src.llm.model.model_ollama.model_ollama_qwen3_5_4b.model_ollama_qwen3_5_4b_config import ModelOllamaQwen3_5_4BConfig
from src.llm.model.model_ollama.model_ollama_qwen3_5_9b.model_ollama_qwen3_5_9b_config import ModelOllamaQwen3_5_9BConfig
from src.llm.model.model_ollama.model_ollama_qwen3_1_7b.model_ollama_qwen3_1_7b_config import ModelOllamaQwen3_1_7BConfig
from src.llm.model.model_ollama.model_ollama_qwen3_vl_8b_thinking.model_ollama_qwen3_vl_8b_thinking import ModelOllamaQwen3VL8BThinking
from src.llm.model.model_ollama.model_ollama_qwen3_embedding_0_6b.model_ollama_qwen3_embedding_0_6b import ModelOllamaQwen3Embedding0_6B
from src.llm.model.model_ollama.model_ollama_qwen3_vl_8b_thinking.model_ollama_qwen3_vl_8b_thinking_config import ModelOllamaQwen3VL8BThinkingConfig
from src.llm.model.model_ollama.model_ollama_qwen3_embedding_0_6b.model_ollama_qwen3_embedding_0_6b_config import ModelOllamaQwen3Embedding0_6BConfig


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
            case ModelTypeOllama.MODEL_QWEN_3_5_9B:
                return ModelOllamaQwen3_5_9B(ModelOllamaQwen3_5_9BConfig())
            case ModelTypeOllama.MODEL_QWEN_3_1_7B:
                return ModelOllamaQwen3_1_7B(ModelOllamaQwen3_1_7BConfig())
            case ModelTypeOllama.MODEL_QWEN_3_14B:
                return ModelOllamaQwen3_14B(ModelOllamaQwen3_14BConfig())
            case ModelTypeOllama.MODEL_QWEN_3_VL_8B_THINKING:
                return ModelOllamaQwen3VL8BThinking(ModelOllamaQwen3VL8BThinkingConfig())
            case ModelTypeOllama.MODEL_QWEN_3_EMBEDDING_0_6B:
                return ModelOllamaQwen3Embedding0_6B(ModelOllamaQwen3Embedding0_6BConfig())
            case _:
                raise ValueError(f"Unsupported Ollama model type: {type}")
