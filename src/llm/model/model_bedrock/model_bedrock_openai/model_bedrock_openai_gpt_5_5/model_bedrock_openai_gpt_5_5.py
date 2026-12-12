from src.llm.model.model_bedrock.model_bedrock_openai.model_bedrock_openai_base import ModelBedrockOpenAIBase
from src.llm.model.model_bedrock.model_bedrock_openai.model_bedrock_openai_type import ModelTypeBedrockOpenAI
from src.llm.model.model_bedrock.model_bedrock_openai.model_bedrock_openai_gpt_5_5.model_bedrock_openai_gpt_5_5_config import ModelBedrockOpenAIGpt5_5Config


class ModelBedrockOpenAIGpt5_5(ModelBedrockOpenAIBase):
    """OpenAI GPT-5.5 served through AWS Bedrock.
    It is the most capable OpenAI model in the sandbox and suits hard reasoning, coding and agentic work.
    It is called through the OpenAI SDK with the Responses API on the OpenAI compatible endpoint of Bedrock.
    A short lived Bedrock token is generated from the AWS credentials on every call, so no API key is stored.
    The call itself is implemented in the OpenAI base, which sends the whole conversation and returns an AI message."""

    def __init__(self, config: ModelBedrockOpenAIGpt5_5Config) -> None:
        super().__init__(config)

    def get_type(self) -> ModelTypeBedrockOpenAI:
        return ModelTypeBedrockOpenAI.MODEL_GPT_5_5

    def clone(self) -> ModelBedrockOpenAIGpt5_5:
        return ModelBedrockOpenAIGpt5_5(self._config.model_copy(deep = True))
