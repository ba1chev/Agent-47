from boto3 import Session
from anthropic import AnthropicBedrockMantle, omit

from src.llm.message.message_ai.message_ai import MessageAI
from src.llm.message.message_human.message_human import MessageHuman
from src.llm.model.model_bedrock.model_bedrock_anthropic.model_bedrock_anthropic_base import ModelBedrockAnthropicBase
from src.llm.model.model_bedrock.model_bedrock_anthropic.model_bedrock_anthropic_type import ModelTypeBedrockAnthropic
from src.llm.model.model_bedrock.model_bedrock_anthropic.model_bedrock_anthropic_claude_sonnet_5.model_bedrock_anthropic_claude_sonnet_5_config import ModelBedrockAnthropicClaudeSonnet5Config


class ModelBedrockAnthropicClaudeSonnet5(ModelBedrockAnthropicBase):
    """Claude Sonnet 5 served through AWS Bedrock.
    It balances speed, cost and capability, which makes it a good default for everyday agent work.
    It costs less than Opus and answers faster, at the price of some depth on the hardest tasks.
    Each call sends a single human message and returns the model's reply as an AI message.
    No conversation history is kept between calls."""

    def __init__(self, config: ModelBedrockAnthropicClaudeSonnet5Config) -> None:
        super().__init__(config)

    def invoke(self, input: MessageHuman) -> MessageAI:
        client = AnthropicBedrockMantle(
            aws_region = self._config.aws_region or Session().region_name
        )
        with client.messages.stream(
            model = ModelTypeBedrockAnthropic.MODEL_CLAUDE_SONNET_5.value,
            max_tokens = self._config.max_output_tokens,
            output_config = {"effort": self._config.effort} if self._config.effort else omit,
            cache_control = {"type": "ephemeral"} if self._config.prompt_caching else omit,
            messages = [{"role": "user", "content": input.content}]
        ) as stream:
            response = stream.get_final_message()
        if response.stop_reason == "refusal":
            raise RuntimeError(f"Claude Sonnet 5 declined the request: {response.stop_details}")
        return MessageAI(content = "".join(block.text for block in response.content if block.type == "text"))

    def clone(self) -> ModelBedrockAnthropicClaudeSonnet5:
        return ModelBedrockAnthropicClaudeSonnet5(self._config.model_copy(deep = True))
