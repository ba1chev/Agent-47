from src.model.model_bedrock.model_bedrock_anthropic.model_bedrock_anthropic_type import ModelTypeBedrockAnthropic
from src.model.model_bedrock.model_bedrock_anthropic.model_bedrock_anthropic_base import ModelBedrockAnthropicBase
from src.model.model_bedrock.model_bedrock_anthropic.model_bedrock_anthropic_factory.model_bedrock_anthropic_factory_base import ModelBedrockAnthropicFactoryBase


class ModelBedrockAnthropicFactory(ModelBedrockAnthropicFactoryBase):
    """Default factory for all Anthropic Claude models on AWS Bedrock.
    Each model it creates receives its own config class with that model's default settings.
    The requested ModelTypeBedrockAnthropic member selects which model class is instantiated.
    Supporting a new Claude model means adding a case here for its member.
    An unknown type raises an error instead of silently returning nothing."""

    def create(self, type: ModelTypeBedrockAnthropic) -> ModelBedrockAnthropicBase:
        match type:
            case _:
                raise ValueError(f"Unsupported Bedrock Anthropic model type: {type}")
