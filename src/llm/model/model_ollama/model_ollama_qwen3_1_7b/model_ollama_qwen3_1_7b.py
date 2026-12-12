from langchain_ollama.chat_models import ChatOllama

from src.llm.message.message_ai.message_ai import MessageAI
from src.llm.message.message_human.message_human import MessageHuman
from src.llm.model.model_ollama.model_ollama_base import ModelOllamaBase
from src.llm.model.model_ollama.model_ollama_type import ModelTypeOllama
from src.llm.model.model_ollama.model_ollama_qwen3_1_7b.model_ollama_qwen3_1_7b_config import ModelOllamaQwen3_1_7BConfig


class ModelOllamaQwen3_1_7B(ModelOllamaBase):
    """The qwen3:1.7b model running on a local Ollama server.
    It is the smallest chat model in the sandbox and the fastest to answer, which suits quick experiments.
    It supports thinking and tool calling but not image input.
    Each call sends a single human message and returns the model's reply as an AI message.
    No conversation history is kept between calls."""

    def __init__(self, config: ModelOllamaQwen3_1_7BConfig) -> None:
        super().__init__(config)

    def invoke(self, input: MessageHuman) -> MessageAI:
        response = ChatOllama(
            model = ModelTypeOllama.MODEL_QWEN_3_1_7B.value,
            temperature = self._config.temperature,
            top_p = self._config.top_p,
            top_k = self._config.top_k,
            num_predict = self._config.max_output_tokens,
            num_ctx = self._config.max_input_tokens
        ).invoke(input.content)
        return MessageAI(content = response.content)

    def clone(self) -> ModelOllamaQwen3_1_7B:
        return ModelOllamaQwen3_1_7B(self._config.model_copy(deep = True))
