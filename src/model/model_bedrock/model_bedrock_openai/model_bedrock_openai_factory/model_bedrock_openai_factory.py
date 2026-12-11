from src.model.model_bedrock.model_bedrock_openai.model_bedrock_openai_type import ModelTypeBedrockOpenAI
from src.model.model_bedrock.model_bedrock_openai.model_bedrock_openai_base import ModelBedrockOpenAIBase
from src.model.model_bedrock.model_bedrock_openai.model_bedrock_openai_factory.model_bedrock_openai_factory_base import ModelBedrockOpenAIFactoryBase


class ModelBedrockOpenAIFactory(ModelBedrockOpenAIFactoryBase):
    """Default factory for all OpenAI models on AWS Bedrock.
    Each model it creates receives its own config class with that model's default settings.
    The requested ModelTypeBedrockOpenAI member selects which model class is instantiated.
    Supporting a new OpenAI model means adding a case here for its member.
    An unknown type raises an error instead of silently returning nothing."""

    def create(self, type: ModelTypeBedrockOpenAI) -> ModelBedrockOpenAIBase:
        match type:
            case _:
                raise ValueError(f"Unsupported Bedrock OpenAI model type: {type}")
