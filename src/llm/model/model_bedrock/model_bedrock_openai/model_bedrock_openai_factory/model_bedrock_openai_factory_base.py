from abc import ABC, abstractmethod

from src.llm.model.model_bedrock.model_bedrock_openai.model_bedrock_openai_type import ModelTypeBedrockOpenAI
from src.llm.model.model_bedrock.model_bedrock_openai.model_bedrock_openai_base import ModelBedrockOpenAIBase


class ModelBedrockOpenAIFactoryBase(ABC):
    """Common interface for factories that build OpenAI models on AWS Bedrock.
    It turns a ModelTypeBedrockOpenAI into a ready to use implementation of ModelBedrockOpenAIBase.
    The Bedrock factory delegates to it whenever an OpenAI model is requested.
    Keeping it separate means the OpenAI specific setup stays inside the OpenAI package.
    Subclasses must implement create and decide how each OpenAI model is built."""

    @abstractmethod
    def create(self, type: ModelTypeBedrockOpenAI) -> ModelBedrockOpenAIBase:
        raise NotImplementedError("Must be implemented")
