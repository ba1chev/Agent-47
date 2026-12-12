from src.llm.model.model_bedrock.model_bedrock_anthropic.model_bedrock_anthropic_base import ModelBedrockAnthropicBase
from src.llm.model.model_bedrock.model_bedrock_anthropic.model_bedrock_anthropic_type import ModelTypeBedrockAnthropic
from src.llm.model.model_bedrock.model_bedrock_anthropic.model_bedrock_anthropic_claude_sonnet_5.model_bedrock_anthropic_claude_sonnet_5_config import ModelBedrockAnthropicClaudeSonnet5Config


class ModelBedrockAnthropicClaudeSonnet5(ModelBedrockAnthropicBase):
    """Claude Sonnet 5 served through AWS Bedrock.
    It balances speed, cost and capability, which makes it a good default for everyday agent work.
    It costs less than Opus and answers faster, at the price of some depth on the hardest tasks.
    Each call sends the whole conversation and returns the model's reply as an AI message.
    The call itself is implemented in the family base, so this class only says which model it is."""

    def __init__(self, config: ModelBedrockAnthropicClaudeSonnet5Config) -> None:
        super().__init__(config)

    def get_type(self) -> ModelTypeBedrockAnthropic:
        return ModelTypeBedrockAnthropic.MODEL_CLAUDE_SONNET_5

    def clone(self) -> ModelBedrockAnthropicClaudeSonnet5:
        return ModelBedrockAnthropicClaudeSonnet5(self._config.model_copy(deep = True))
