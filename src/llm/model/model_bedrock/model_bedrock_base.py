from src.llm.model.model_base import ModelBase
from src.llm.model.model_config import ModelConfig
from src.llm.message.message_ai.message_ai import MessageAI
from src.llm.message.message_human.message_human import MessageHuman


class ModelBedrockBase(ModelBase[
    MessageHuman, MessageAI
]):
    """Common base for every model that is served through AWS Bedrock.
    It groups the Bedrock models so the Bedrock factory can return any of them under one type.
    The models must be enabled in the AWS account and valid AWS credentials must be available.
    Every model takes a human message and returns an AI message.
    Vendor specific bases build on it, because each vendor on Bedrock uses its own client and parameters."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
