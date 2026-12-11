from typing import TypeVar

from src.model.model_base import ModelBase
from src.model.model_config import ModelConfig

TModelOllamaInput = TypeVar("TModelOllamaInput")
TModelOllamaOutput = TypeVar("TModelOllamaOutput")


class ModelOllamaBase(ModelBase[
    TModelOllamaInput, TModelOllamaOutput
]):
    """Common base for every model that runs on a local Ollama server.
    It groups the Ollama models so the Ollama factory can return any of them under one type.
    The models must already be pulled into Ollama and the server must be running.
    Input and output types stay generic, so each concrete model decides what it accepts and returns.
    Subclasses implement invoke and pass their own config to the Ollama client."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
