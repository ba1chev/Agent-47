from typing import TypeVar

from src.model.model_base import ModelBase
from src.model.model_config import ModelConfig

TModelBedrockInput = TypeVar("TModelBedrockInput")
TModelBedrockOutput = TypeVar("TModelBedrockOutput")


class ModelBedrockBase(ModelBase[
    TModelBedrockInput, TModelBedrockOutput
]):
    """Common base for every model that is served through AWS Bedrock.
    It groups the Bedrock models so the Bedrock factory can return any of them under one type.
    The models must be enabled in the AWS account and valid AWS credentials must be available.
    Input and output types stay generic, so each concrete model decides what it accepts and returns.
    Vendor specific bases build on it, because each vendor on Bedrock uses its own client and parameters."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
