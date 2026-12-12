from langchain_ollama.chat_models import ChatOllama

from src.llm.message.message_ai.message_ai import MessageAI
from src.llm.message.message_human.message_human import MessageHuman
from src.llm.model.model_ollama.model_ollama_base import ModelOllamaBase
from src.llm.model.model_ollama.model_ollama_type import ModelTypeOllama
from src.llm.model.model_ollama.model_ollama_qwen3_5_9b.model_ollama_qwen3_5_9b_config import ModelOllamaQwen3_5_9BConfig


class ModelOllamaQwen3_5_9B(ModelOllamaBase):
    """The qwen3.5:9b model running on a local Ollama server.
    It is a mid sized model that gives noticeably better answers than the 4b version at the cost of speed.
    It supports thinking, tool calling and image input.
    Each call sends a single human message and returns the model's reply as an AI message.
    No conversation history is kept between calls."""

    def __init__(self, config: ModelOllamaQwen3_5_9BConfig) -> None:
        super().__init__(config)

    def invoke(self, input: MessageHuman) -> MessageAI:
        response = ChatOllama(
            model = ModelTypeOllama.MODEL_QWEN_3_5_9B.value,
            temperature = self._config.temperature,
            top_p = self._config.top_p,
            top_k = self._config.top_k,
            num_predict = self._config.max_output_tokens,
            num_ctx = self._config.max_input_tokens
        ).invoke(input.content)
        return MessageAI(content = response.content)

    def clone(self) -> ModelOllamaQwen3_5_9B:
        return ModelOllamaQwen3_5_9B(self._config.model_copy(deep = True))
