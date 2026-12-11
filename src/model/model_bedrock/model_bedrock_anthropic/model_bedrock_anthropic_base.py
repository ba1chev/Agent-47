from typing import TypeVar

from src.model.model_config import ModelConfig
from src.model.model_bedrock.model_bedrock_base import ModelBedrockBase

TModelBedrockAnthropicInput = TypeVar("TModelBedrockAnthropicInput")
TModelBedrockAnthropicOutput = TypeVar("TModelBedrockAnthropicOutput")


class ModelBedrockAnthropicBase(ModelBedrockBase[
    TModelBedrockAnthropicInput, TModelBedrockAnthropicOutput
]):
    """Common base for every Anthropic Claude model served through AWS Bedrock.
    It groups the Claude models so the Anthropic factory can return any of them under one type.
    Claude models are called through the Anthropic SDK and its dedicated Bedrock client.
    Their settings differ from other vendors, for example effort and prompt caching instead of sampling parameters.
    Subclasses implement invoke and pass their own config to the Anthropic client."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
