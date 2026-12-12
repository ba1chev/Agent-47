from abc import ABC, abstractmethod

from src.llm.model.model_bedrock.model_bedrock_type import ModelTypeBedrock
from src.llm.model.model_bedrock.model_bedrock_base import ModelBedrockBase


class ModelBedrockFactoryBase(ABC):
    """Common interface for factories that build models served through AWS Bedrock.
    It turns a ModelTypeBedrock into a ready to use implementation of ModelBedrockBase.
    The top level model factory delegates to it whenever a Bedrock model is requested.
    Keeping it separate means the Bedrock specific setup stays inside the Bedrock package.
    Subclasses must implement create and decide which vendor factory handles each type."""

    @abstractmethod
    def create(self, type: ModelTypeBedrock) -> ModelBedrockBase:
        raise NotImplementedError("Must be implemented")
