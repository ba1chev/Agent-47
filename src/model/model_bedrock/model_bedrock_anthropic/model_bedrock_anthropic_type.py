from enum import Enum
from src.model.model_bedrock.model_bedrock_type import ModelTypeBedrock


class ModelTypeBedrockAnthropic(ModelTypeBedrock, Enum):
    """Lists the Anthropic Claude models that can be created through AWS Bedrock.
    Each member maps to one concrete subclass of ModelBedrockAnthropicBase.
    Being a subclass of ModelTypeBedrock, its values tell the Bedrock factory to use the Anthropic factory.
    Adding a new Claude model means adding a member here, a model class, a config class and a factory case.
    The numeric values carry no meaning of their own and only need to be unique."""

    MODEL_CLAUDE_OPUS_5 = 0
    MODEL_CLAUDE_SONNET_5 = 1
