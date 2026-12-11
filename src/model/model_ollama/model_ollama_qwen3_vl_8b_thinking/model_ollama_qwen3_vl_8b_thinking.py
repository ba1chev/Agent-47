from langchain_ollama.chat_models import ChatOllama

from src.model.model_ollama.model_ollama_base import ModelOllamaBase
from src.model.model_ollama.model_ollama_qwen3_vl_8b_thinking.model_ollama_qwen3_vl_8b_thinking_config import ModelOllamaQwen3VL8BThinkingConfig


class ModelOllamaQwen3VL8BThinking(ModelOllamaBase[str, str]):
    """The qwen3-vl:8b-thinking model running on a local Ollama server.
    It is a vision language model tuned for thinking, which suits tasks that involve images.
    It also supports tool calling and plain text conversations.
    Each call sends a single message and returns the model's reply as plain text.
    No conversation history is kept between calls."""

    _config: ModelOllamaQwen3VL8BThinkingConfig

    def __init__(self, config: ModelOllamaQwen3VL8BThinkingConfig) -> None:
        super().__init__(config)

    def invoke(self, input: str) -> str:
        return ChatOllama(
            model = "qwen3-vl:8b-thinking",
            temperature = self._config.temperature,
            top_p = self._config.top_p,
            top_k = self._config.top_k,
            num_predict = self._config.max_output_tokens,
            num_ctx = self._config.max_input_tokens
        ).invoke(input).content
