from src.llm.model.model_ollama.model_ollama_base import ModelOllamaBase
from src.llm.model.model_ollama.model_ollama_type import ModelTypeOllama
from src.llm.model.model_ollama.model_ollama_qwen3_vl_8b_thinking.model_ollama_qwen3_vl_8b_thinking_config import ModelOllamaQwen3VL8BThinkingConfig


class ModelOllamaQwen3VL8BThinking(ModelOllamaBase):
    """The qwen3-vl:8b-thinking model running on a local Ollama server.
    It is a vision language model tuned for thinking, which suits tasks that involve images.
    It also supports tool calling and plain text conversations.
    Each call sends the whole conversation and returns the model's reply as an AI message.
    The call itself is implemented in the family base, so this class only says which model it is."""

    def __init__(self, config: ModelOllamaQwen3VL8BThinkingConfig) -> None:
        super().__init__(config)

    def get_type(self) -> ModelTypeOllama:
        return ModelTypeOllama.MODEL_QWEN_3_VL_8B_THINKING

    def clone(self) -> ModelOllamaQwen3VL8BThinking:
        return ModelOllamaQwen3VL8BThinking(self._config.model_copy(deep = True))
