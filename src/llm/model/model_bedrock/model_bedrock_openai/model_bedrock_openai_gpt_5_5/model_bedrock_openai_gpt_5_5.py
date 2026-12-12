from openai import OpenAI, omit
from aws_bedrock_token_generator import provide_token

from src.llm.message.message_ai.message_ai import MessageAI
from src.llm.message.message_human.message_human import MessageHuman
from src.llm.model.model_bedrock.model_bedrock_openai.model_bedrock_openai_base import ModelBedrockOpenAIBase
from src.llm.model.model_bedrock.model_bedrock_openai.model_bedrock_openai_type import ModelTypeBedrockOpenAI
from src.llm.model.model_bedrock.model_bedrock_openai.model_bedrock_openai_gpt_5_5.model_bedrock_openai_gpt_5_5_config import ModelBedrockOpenAIGpt5_5Config


class ModelBedrockOpenAIGpt5_5(ModelBedrockOpenAIBase):
    """OpenAI GPT-5.5 served through AWS Bedrock.
    It is the most capable OpenAI model in the sandbox and suits hard reasoning, coding and agentic work.
    It is called through the OpenAI SDK with the Responses API on the OpenAI compatible endpoint of Bedrock.
    A short lived Bedrock token is generated from the AWS credentials on every call, so no API key is stored.
    Each call sends a single human message, returns the reply as an AI message and keeps no history."""

    def __init__(self, config: ModelBedrockOpenAIGpt5_5Config) -> None:
        super().__init__(config)

    def invoke(self, input: MessageHuman) -> MessageAI:
        client = OpenAI(
            api_key = provide_token(region = self._config.aws_region),
            base_url = f"https://bedrock-mantle.{self._config.aws_region}.api.aws/openai/v1"
        )
        with client.responses.stream(
            model = ModelTypeBedrockOpenAI.MODEL_GPT_5_5.value,
            max_output_tokens = self._config.max_output_tokens,
            reasoning = {"effort": self._config.reasoning_effort} if self._config.reasoning_effort else omit,
            input = input.content
        ) as stream:
            response = stream.get_final_response()
        if response.status != "completed":
            raise RuntimeError(f"OpenAI GPT-5.5 did not complete the response: {response.status} {response.incomplete_details}")
        return MessageAI(content = response.output_text)

    def clone(self) -> ModelBedrockOpenAIGpt5_5:
        return ModelBedrockOpenAIGpt5_5(self._config.model_copy(deep = True))
