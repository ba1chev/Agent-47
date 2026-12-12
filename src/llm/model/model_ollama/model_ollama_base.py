from src.llm.model.model_base import ModelBase
from src.llm.model.model_config import ModelConfig
from src.llm.message.message_ai.message_ai import MessageAI
from src.llm.message.message_human.message_human import MessageHuman


class ModelOllamaBase(ModelBase[
    MessageHuman, MessageAI
]):
    """Common base for every model that runs on a local Ollama server.
    It groups the Ollama models so the Ollama factory can return any of them under one type.
    The models must already be pulled into Ollama and the server must be running.
    Every model takes a human message and returns an AI message.
    Subclasses implement invoke and pass their own config to the Ollama client."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
