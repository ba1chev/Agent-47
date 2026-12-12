from src.llm.model.model_bedrock.model_bedrock_anthropic.model_bedrock_anthropic_base import ModelBedrockAnthropicBase
from src.llm.model.model_bedrock.model_bedrock_anthropic.model_bedrock_anthropic_type import ModelTypeBedrockAnthropic
from src.llm.model.model_bedrock.model_bedrock_anthropic.model_bedrock_anthropic_claude_opus_5.model_bedrock_anthropic_claude_opus_5_config import ModelBedrockAnthropicClaudeOpus5Config


class ModelBedrockAnthropicClaudeOpus5(ModelBedrockAnthropicBase):
    """Claude Opus 5 served through AWS Bedrock.
    It is strongest on long running agentic work and coding.
    It is the most capable and the most expensive Claude model in the sandbox.
    Each call sends the whole conversation and returns the model's reply as an AI message.
    The call itself is implemented in the family base, so this class only says which model it is."""

    def __init__(self, config: ModelBedrockAnthropicClaudeOpus5Config) -> None:
        super().__init__(config)

    def get_type(self) -> ModelTypeBedrockAnthropic:
        return ModelTypeBedrockAnthropic.MODEL_CLAUDE_OPUS_5

    def clone(self) -> ModelBedrockAnthropicClaudeOpus5:
        return ModelBedrockAnthropicClaudeOpus5(self._config.model_copy(deep = True))
