from abc import ABC, abstractmethod

from src.llm.model.model_type import ModelType
from src.llm.model.model_base import ModelBase


class ModelFactoryBase(ABC):
    """Common interface for objects that build model instances.
    It turns a ModelType into a ready to use implementation of ModelBase.
    Agents ask a factory for a model instead of constructing provider classes themselves.
    This keeps provider specific setup, such as configuration, in a single place.
    Subclasses must implement create and decide how each model type is built."""

    @abstractmethod
    def create(self, type: ModelType) -> ModelBase:
        raise NotImplementedError("Must be implemented")