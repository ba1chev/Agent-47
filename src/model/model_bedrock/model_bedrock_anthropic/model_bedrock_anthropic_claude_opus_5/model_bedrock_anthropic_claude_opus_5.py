from boto3 import Session
from anthropic import AnthropicBedrockMantle, BetaFallbackState, BetaRefusalFallbackMiddleware, omit

from src.model.model_bedrock.model_bedrock_anthropic.model_bedrock_anthropic_base import ModelBedrockAnthropicBase
from src.model.model_bedrock.model_bedrock_anthropic.model_bedrock_anthropic_claude_opus_5.model_bedrock_anthropic_claude_opus_5_config import ModelBedrockAnthropicClaudeOpus5Config


class ModelBedrockAnthropicClaudeOpus5(ModelBedrockAnthropicBase[str, str]):
    """Claude Opus 5 served through AWS Bedrock.
    It is strongest on long running agentic work and coding.
    Its safety classifiers can decline a request, so a declined call is retried once on Claude Opus 4.8.
    Each call sends a single message and returns the model's reply as plain text.
    No conversation history is kept between calls."""

    def __init__(self, config: ModelBedrockAnthropicClaudeOpus5Config) -> None:
        super().__init__(config)

    def invoke(self, input: str) -> str:
        client = AnthropicBedrockMantle(
            aws_region = self._config.aws_region or Session().region_name,
            middleware = [BetaRefusalFallbackMiddleware([{"model": "anthropic.claude-opus-4-8"}])]
        )
        with BetaFallbackState(), client.beta.messages.stream(
            model = "anthropic.claude-opus-5",
            max_tokens = self._config.max_output_tokens,
            output_config = {"effort": self._config.effort} if self._config.effort else omit,
            cache_control = {"type": "ephemeral"} if self._config.prompt_caching else omit,
            messages = [{"role": "user", "content": input}]
        ) as stream:
            response = stream.get_final_message()
        if response.stop_reason == "refusal":
            raise RuntimeError(f"Claude Opus 5 and its fallback declined the request: {response.stop_details}")
        return "".join(block.text for block in response.content if block.type == "text")
