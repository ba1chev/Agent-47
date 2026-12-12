from src.llm.model.model_ollama.model_ollama_base import ModelOllamaBase
from src.llm.model.model_ollama.model_ollama_type import ModelTypeOllama
from src.llm.model.model_ollama.model_ollama_qwen3_1_7b.model_ollama_qwen3_1_7b_config import ModelOllamaQwen3_1_7BConfig


class ModelOllamaQwen3_1_7B(ModelOllamaBase):
    """The qwen3:1.7b model running on a local Ollama server.
    It is the smallest chat model in the sandbox and the fastest to answer, which suits quick experiments.
    It supports thinking and tool calling but not image input.
    Each call sends the whole conversation and returns the model's reply as an AI message.
    The call itself is implemented in the family base, so this class only says which model it is."""

    def __init__(self, config: ModelOllamaQwen3_1_7BConfig) -> None:
        super().__init__(config)

    def get_type(self) -> ModelTypeOllama:
        return ModelTypeOllama.MODEL_QWEN_3_1_7B

    def clone(self) -> ModelOllamaQwen3_1_7B:
        return ModelOllamaQwen3_1_7B(self._config.model_copy(deep = True))
