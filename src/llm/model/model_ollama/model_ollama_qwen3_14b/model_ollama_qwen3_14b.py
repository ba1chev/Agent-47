from src.llm.model.model_ollama.model_ollama_base import ModelOllamaBase
from src.llm.model.model_ollama.model_ollama_type import ModelTypeOllama
from src.llm.model.model_ollama.model_ollama_qwen3_14b.model_ollama_qwen3_14b_config import ModelOllamaQwen3_14BConfig


class ModelOllamaQwen3_14B(ModelOllamaBase):
    """The qwen3:14b model running on a local Ollama server.
    It is the largest model in the sandbox and gives the best answers at the cost of speed and memory.
    It supports thinking and tool calling but not image input.
    Each call sends the whole conversation and returns the model's reply as an AI message.
    The call itself is implemented in the family base, so this class only says which model it is."""

    def __init__(self, config: ModelOllamaQwen3_14BConfig) -> None:
        super().__init__(config)

    def get_type(self) -> ModelTypeOllama:
        return ModelTypeOllama.MODEL_QWEN_3_14B

    def clone(self) -> ModelOllamaQwen3_14B:
        return ModelOllamaQwen3_14B(self._config.model_copy(deep = True))
