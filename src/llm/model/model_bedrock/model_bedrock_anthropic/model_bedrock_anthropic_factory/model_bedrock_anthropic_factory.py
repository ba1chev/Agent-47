from src.llm.model.model_bedrock.model_bedrock_anthropic.model_bedrock_anthropic_type import ModelTypeBedrockAnthropic
from src.llm.model.model_bedrock.model_bedrock_anthropic.model_bedrock_anthropic_base import ModelBedrockAnthropicBase
from src.llm.model.model_bedrock.model_bedrock_anthropic.model_bedrock_anthropic_factory.model_bedrock_anthropic_factory_base import ModelBedrockAnthropicFactoryBase
from src.llm.model.model_bedrock.model_bedrock_anthropic.model_bedrock_anthropic_claude_opus_5.model_bedrock_anthropic_claude_opus_5 import ModelBedrockAnthropicClaudeOpus5
from src.llm.model.model_bedrock.model_bedrock_anthropic.model_bedrock_anthropic_claude_sonnet_5.model_bedrock_anthropic_claude_sonnet_5 import ModelBedrockAnthropicClaudeSonnet5
from src.llm.model.model_bedrock.model_bedrock_anthropic.model_bedrock_anthropic_claude_opus_5.model_bedrock_anthropic_claude_opus_5_config import ModelBedrockAnthropicClaudeOpus5Config
from src.llm.model.model_bedrock.model_bedrock_anthropic.model_bedrock_anthropic_claude_sonnet_5.model_bedrock_anthropic_claude_sonnet_5_config import ModelBedrockAnthropicClaudeSonnet5Config


class ModelBedrockAnthropicFactory(ModelBedrockAnthropicFactoryBase):
    """Default factory for all Anthropic Claude models on AWS Bedrock.
    Each model it creates receives its own config class with that model's default settings.
    The requested ModelTypeBedrockAnthropic member selects which model class is instantiated.
    Supporting a new Claude model means adding a case here for its member.
    An unknown type raises an error instead of silently returning nothing."""

    def create(self, type: ModelTypeBedrockAnthropic) -> ModelBedrockAnthropicBase:
        match type:
            case ModelTypeBedrockAnthropic.MODEL_CLAUDE_OPUS_5:
                return ModelBedrockAnthropicClaudeOpus5(ModelBedrockAnthropicClaudeOpus5Config())
            case ModelTypeBedrockAnthropic.MODEL_CLAUDE_SONNET_5:
                return ModelBedrockAnthropicClaudeSonnet5(ModelBedrockAnthropicClaudeSonnet5Config())
            case _:
                raise ValueError(f"Unsupported Bedrock Anthropic model type: {type}")
