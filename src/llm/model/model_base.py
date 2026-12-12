from typing import Generic, TypeVar
from abc import ABC, abstractmethod

from src.llm.model.model_config import ModelConfig

TModelInput = TypeVar("TModelInput")
TModelOutput = TypeVar("TModelOutput")


class ModelBase(ABC, Generic[
    TModelInput, TModelOutput
]):
    """Common interface for every language model provider.
    It hides the details of a specific SDK behind a single invoke method.
    Agents depend on this interface, so a provider can be swapped without changing agent logic.
    The output type is generic, so a model can return plain text or a structured result.
    Subclasses must implement invoke and send the message to their provider."""

    def __init__(self, config: ModelConfig) -> None:
        self._config: ModelConfig = config

    @abstractmethod
    def invoke(self, input: TModelInput) -> TModelOutput:
        raise NotImplementedError("Must be implemented")

    @abstractmethod
    def clone(self) -> ModelBase:
        raise NotImplementedError("Must be implemented")
