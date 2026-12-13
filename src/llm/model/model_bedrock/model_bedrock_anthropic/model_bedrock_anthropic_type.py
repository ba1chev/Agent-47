from enum import Enum
from src.llm.model.model_bedrock.model_bedrock_type import ModelTypeBedrock


class ModelTypeBedrockAnthropic(ModelTypeBedrock, Enum):
    """Lists the Anthropic Claude models that can be created through AWS Bedrock.
    Each member maps to one concrete subclass of ModelBedrockAnthropicBase.
    Being a subclass of ModelTypeBedrock, its values tell the Bedrock factory to use the Anthropic factory.
    Adding a new Claude model means adding a member here, a model class, a config class and a factory case.
    Each value is the EU inference profile the provider expects, so requests stay in the EU and model classes never repeat it as a string."""

    MODEL_CLAUDE_OPUS_5 = "eu.anthropic.claude-opus-5"
    MODEL_CLAUDE_SONNET_5 = "eu.anthropic.claude-sonnet-5"
