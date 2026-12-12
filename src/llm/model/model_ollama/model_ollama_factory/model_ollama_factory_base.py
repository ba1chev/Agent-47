from abc import ABC, abstractmethod

from src.llm.model.model_ollama.model_ollama_type import ModelTypeOllama
from src.llm.model.model_ollama.model_ollama_base import ModelOllamaBase


class ModelOllamaFactoryBase(ABC):
    """Common interface for factories that build Ollama models.
    It turns a ModelTypeOllama into a ready to use implementation of ModelOllamaBase.
    The top level model factory delegates to it whenever an Ollama model is requested.
    Keeping it separate means the Ollama specific setup stays inside the Ollama package.
    Subclasses must implement create and decide how each Ollama model is built."""

    @abstractmethod
    def create(self, type: ModelTypeOllama) -> ModelOllamaBase:
        raise NotImplementedError("Must be implemented")
