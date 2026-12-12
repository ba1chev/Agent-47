from src.llm.model.model_bedrock.model_bedrock_type import ModelTypeBedrock
from src.llm.model.model_bedrock.model_bedrock_base import ModelBedrockBase
from src.llm.model.model_bedrock.model_bedrock_openai.model_bedrock_openai_type import ModelTypeBedrockOpenAI
from src.llm.model.model_bedrock.model_bedrock_factory.model_bedrock_factory_base import ModelBedrockFactoryBase
from src.llm.model.model_bedrock.model_bedrock_anthropic.model_bedrock_anthropic_type import ModelTypeBedrockAnthropic
from src.llm.model.model_bedrock.model_bedrock_openai.model_bedrock_openai_factory.model_bedrock_openai_factory import ModelBedrockOpenAIFactory
from src.llm.model.model_bedrock.model_bedrock_anthropic.model_bedrock_anthropic_factory.model_bedrock_anthropic_factory import ModelBedrockAnthropicFactory


class ModelBedrockFactory(ModelBedrockFactoryBase):
    """Factory for every model served through AWS Bedrock.
    It does not build models itself but hands the request to the factory of the right vendor.
    The vendor is recognised by the enum subclass that the requested type belongs to.
    Supporting a new vendor on Bedrock means adding a case here that delegates to its factory.
    An unknown type raises an error instead of silently returning nothing."""

    def create(self, type: ModelTypeBedrock) -> ModelBedrockBase:
        match type:
            case ModelTypeBedrockAnthropic():
                return ModelBedrockAnthropicFactory().create(type)
            case ModelTypeBedrockOpenAI():
                return ModelBedrockOpenAIFactory().create(type)
            case _:
                raise ValueError(f"Unsupported Bedrock model type: {type}")
