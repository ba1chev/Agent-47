from typing import Generic, TypeVar
from abc import ABC, abstractmethod

from src.llm.model.model_type import ModelType
from src.llm.model.model_config import ModelConfig

TModelInput = TypeVar("TModelInput")
TModelOutput = TypeVar("TModelOutput")


class ModelBase(ABC, Generic[
    TModelInput, TModelOutput
]):
    """Common interface for every language model provider.
    It hides the details of a specific SDK behind a single invoke method.
    Agents depend on this interface, so a provider can be swapped without changing agent logic.
    Input and output types are generic, so chat models take a conversation while embedding models take plain text.
    Subclasses must say which model they are through get_type and implement invoke and clone."""

    def __init__(self, config: ModelConfig) -> None:
        self._config: ModelConfig = config

    @abstractmethod
    def get_type(self) -> ModelType:
        raise NotImplementedError("Must be implemented")

    @abstractmethod
    def invoke(self, input: TModelInput) -> TModelOutput:
        raise NotImplementedError("Must be implemented")

    @abstractmethod
    def clone(self) -> ModelBase:
        raise NotImplementedError("Must be implemented")
