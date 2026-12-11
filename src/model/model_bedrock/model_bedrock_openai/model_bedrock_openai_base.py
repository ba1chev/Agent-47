from typing import TypeVar

from src.model.model_config import ModelConfig
from src.model.model_bedrock.model_bedrock_base import ModelBedrockBase

TModelBedrockOpenAIInput = TypeVar("TModelBedrockOpenAIInput")
TModelBedrockOpenAIOutput = TypeVar("TModelBedrockOpenAIOutput")


class ModelBedrockOpenAIBase(ModelBedrockBase[
    TModelBedrockOpenAIInput, TModelBedrockOpenAIOutput
]):
    """Common base for every OpenAI model served through AWS Bedrock.
    It groups the OpenAI models so the OpenAI factory can return any of them under one type.
    On Bedrock these are the open weight models that OpenAI publishes, not the models from the OpenAI API.
    Their settings differ from other vendors, for example sampling parameters and reasoning effort.
    Subclasses implement invoke and pass their own config to the Bedrock client."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
