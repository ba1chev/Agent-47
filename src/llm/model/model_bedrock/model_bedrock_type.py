from enum import Enum
from src.llm.model.model_type import ModelType


class ModelTypeBedrock(ModelType, Enum):
    """Abstract base for the enums that identify models served through AWS Bedrock.
    It has no members, so it cannot be used directly and only serves as a common parent.
    Bedrock hosts models from several vendors, and each vendor defines its own subclass that lists its models.
    Being a subclass of ModelType, its values tell the top level factory to use the Bedrock factory.
    The Bedrock factory then recognises the vendor by the subclass of the value it receives."""
