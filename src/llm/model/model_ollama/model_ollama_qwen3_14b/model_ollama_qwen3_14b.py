from langchain_ollama.chat_models import ChatOllama

from src.llm.message.message_ai.message_ai import MessageAI
from src.llm.message.message_human.message_human import MessageHuman
from src.llm.model.model_ollama.model_ollama_base import ModelOllamaBase
from src.llm.model.model_ollama.model_ollama_type import ModelTypeOllama
from src.llm.model.model_ollama.model_ollama_qwen3_14b.model_ollama_qwen3_14b_config import ModelOllamaQwen3_14BConfig


class ModelOllamaQwen3_14B(ModelOllamaBase):
    """The qwen3:14b model running on a local Ollama server.
    It is the largest model in the sandbox and gives the best answers at the cost of speed and memory.
    It supports thinking and tool calling but not image input.
    Each call sends a single human message and returns the model's reply as an AI message.
    No conversation history is kept between calls."""

    def __init__(self, config: ModelOllamaQwen3_14BConfig) -> None:
        super().__init__(config)

    def invoke(self, input: MessageHuman) -> MessageAI:
        response = ChatOllama(
            model = ModelTypeOllama.MODEL_QWEN_3_14B.value,
            temperature = self._config.temperature,
            top_p = self._config.top_p,
            top_k = self._config.top_k,
            num_predict = self._config.max_output_tokens,
            num_ctx = self._config.max_input_tokens
        ).invoke(input.content)
        return MessageAI(content = response.content)

    def clone(self) -> ModelOllamaQwen3_14B:
        return ModelOllamaQwen3_14B(self._config.model_copy(deep = True))
