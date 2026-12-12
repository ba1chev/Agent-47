from src.llm.model.model_ollama.model_ollama_base import ModelOllamaBase
from src.llm.model.model_ollama.model_ollama_type import ModelTypeOllama
from src.llm.model.model_ollama.model_ollama_qwen3_5_9b.model_ollama_qwen3_5_9b_config import ModelOllamaQwen3_5_9BConfig


class ModelOllamaQwen3_5_9B(ModelOllamaBase):
    """The qwen3.5:9b model running on a local Ollama server.
    It is a mid sized model that gives noticeably better answers than the 4b version at the cost of speed.
    It supports thinking, tool calling and image input.
    Each call sends the whole conversation and returns the model's reply as an AI message.
    The call itself is implemented in the family base, so this class only says which model it is."""

    def __init__(self, config: ModelOllamaQwen3_5_9BConfig) -> None:
        super().__init__(config)

    def get_type(self) -> ModelTypeOllama:
        return ModelTypeOllama.MODEL_QWEN_3_5_9B

    def clone(self) -> ModelOllamaQwen3_5_9B:
        return ModelOllamaQwen3_5_9B(self._config.model_copy(deep = True))
