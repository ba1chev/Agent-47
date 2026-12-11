from langchain_ollama.chat_models import ChatOllama

from src.model.model_ollama.model_ollama_base import ModelOllamaBase
from src.model.model_ollama.model_ollama_type import ModelTypeOllama
from src.model.model_ollama.model_ollama_qwen3_5_4b.model_ollama_qwen3_5_4b_config import ModelOllamaQwen3_5_4BConfig


class ModelOllamaQwen3_5_4B(ModelOllamaBase[str, str]):
    """The qwen3.5:4b model running on a local Ollama server.
    It is a small model that supports thinking, tool calling and image input.
    Each call sends a single message and returns the model's reply as plain text.
    The settings from its config are passed to Ollama on every call.
    No conversation history is kept between calls."""

    def __init__(self, config: ModelOllamaQwen3_5_4BConfig) -> None:
        super().__init__(config)

    def invoke(self, input: str) -> str:
        return ChatOllama(
            model = ModelTypeOllama.MODEL_QWEN_3_5_4B.value,
            temperature = self._config.temperature,
            top_p = self._config.top_p,
            top_k = self._config.top_k,
            num_predict = self._config.max_output_tokens,
            num_ctx = self._config.max_input_tokens
        ).invoke(input).content
