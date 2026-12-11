from enum import Enum
from src.model.model_bedrock.model_bedrock_type import ModelTypeBedrock


class ModelTypeBedrockOpenAI(ModelTypeBedrock, Enum):
    """Lists the OpenAI models that can be created through AWS Bedrock.
    Each member maps to one concrete subclass of ModelBedrockOpenAIBase.
    Being a subclass of ModelTypeBedrock, its values tell the Bedrock factory to use the OpenAI factory.
    Adding a new OpenAI model means adding a member here, a model class, a config class and a factory case.
    The numeric values carry no meaning of their own and only need to be unique."""

    MODEL_GPT_5_5 = 0
    MODEL_GPT_5_4 = 1
