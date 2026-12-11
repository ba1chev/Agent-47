from langchain_ollama.chat_models import ChatOllama

from src.model.model_base import ModelBase


class ModelOllama(ModelBase[str, str]):
    """Model provider backed by a local Ollama server.
    It uses the qwen3.5:4b model, which must already be pulled into Ollama.
    Each call sends a single message and returns the model's reply as plain text.
    No conversation history is kept between calls."""

    def invoke(self, input: str) -> str:
        return ChatOllama(
            model = "qwen3.5:4b"
        ).invoke(input).content