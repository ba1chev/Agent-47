from abc import ABC, abstractmethod

from src.llm.model.model_bedrock.model_bedrock_anthropic.model_bedrock_anthropic_type import ModelTypeBedrockAnthropic
from src.llm.model.model_bedrock.model_bedrock_anthropic.model_bedrock_anthropic_base import ModelBedrockAnthropicBase


class ModelBedrockAnthropicFactoryBase(ABC):
    """Common interface for factories that build Anthropic Claude models on AWS Bedrock.
    It turns a ModelTypeBedrockAnthropic into a ready to use implementation of ModelBedrockAnthropicBase.
    The Bedrock factory delegates to it whenever a Claude model is requested.
    Keeping it separate means the Claude specific setup stays inside the Anthropic package.
    Subclasses must implement create and decide how each Claude model is built."""

    @abstractmethod
    def create(self, type: ModelTypeBedrockAnthropic) -> ModelBedrockAnthropicBase:
        raise NotImplementedError("Must be implemented")
