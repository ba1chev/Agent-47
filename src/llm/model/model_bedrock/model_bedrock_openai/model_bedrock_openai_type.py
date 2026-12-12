from enum import Enum
from src.llm.model.model_bedrock.model_bedrock_type import ModelTypeBedrock


class ModelTypeBedrockOpenAI(ModelTypeBedrock, Enum):
    """Lists the OpenAI models that can be created through AWS Bedrock.
    Each member maps to one concrete subclass of ModelBedrockOpenAIBase.
    Being a subclass of ModelTypeBedrock, its values tell the Bedrock factory to use the OpenAI factory.
    Adding a new OpenAI model means adding a member here, a model class, a config class and a factory case.
    Each value is the exact model ID the provider expects, so model classes never repeat it as a string."""

    MODEL_GPT_5_5 = "openai.gpt-5.5"
    MODEL_GPT_5_4 = "openai.gpt-5.4"
