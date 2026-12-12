from src.llm.model.model_bedrock.model_bedrock_openai.model_bedrock_openai_type import ModelTypeBedrockOpenAI
from src.llm.model.model_bedrock.model_bedrock_openai.model_bedrock_openai_base import ModelBedrockOpenAIBase
from src.llm.model.model_bedrock.model_bedrock_openai.model_bedrock_openai_gpt_5_5.model_bedrock_openai_gpt_5_5 import ModelBedrockOpenAIGpt5_5
from src.llm.model.model_bedrock.model_bedrock_openai.model_bedrock_openai_gpt_5_4.model_bedrock_openai_gpt_5_4 import ModelBedrockOpenAIGpt5_4
from src.llm.model.model_bedrock.model_bedrock_openai.model_bedrock_openai_factory.model_bedrock_openai_factory_base import ModelBedrockOpenAIFactoryBase
from src.llm.model.model_bedrock.model_bedrock_openai.model_bedrock_openai_gpt_5_5.model_bedrock_openai_gpt_5_5_config import ModelBedrockOpenAIGpt5_5Config
from src.llm.model.model_bedrock.model_bedrock_openai.model_bedrock_openai_gpt_5_4.model_bedrock_openai_gpt_5_4_config import ModelBedrockOpenAIGpt5_4Config


class ModelBedrockOpenAIFactory(ModelBedrockOpenAIFactoryBase):
    """Default factory for all OpenAI models on AWS Bedrock.
    Each model it creates receives its own config class with that model's default settings.
    The requested ModelTypeBedrockOpenAI member selects which model class is instantiated.
    Supporting a new OpenAI model means adding a case here for its member.
    An unknown type raises an error instead of silently returning nothing."""

    def create(self, type: ModelTypeBedrockOpenAI) -> ModelBedrockOpenAIBase:
        match type:
            case ModelTypeBedrockOpenAI.MODEL_GPT_5_5:
                return ModelBedrockOpenAIGpt5_5(ModelBedrockOpenAIGpt5_5Config())
            case ModelTypeBedrockOpenAI.MODEL_GPT_5_4:
                return ModelBedrockOpenAIGpt5_4(ModelBedrockOpenAIGpt5_4Config())
            case _:
                raise ValueError(f"Unsupported Bedrock OpenAI model type: {type}")
