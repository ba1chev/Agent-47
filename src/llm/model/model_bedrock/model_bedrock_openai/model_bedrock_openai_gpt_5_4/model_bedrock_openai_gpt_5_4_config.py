from pydantic import Field
from typing import Literal, Optional

from src.llm.model.model_config import ModelConfig


class ModelBedrockOpenAIGpt5_4Config(ModelConfig):
    """Settings for OpenAI GPT-5.4 served through AWS Bedrock.
    The main control is reasoning effort, which sets how long the model thinks before it answers.
    Prompt caching is applied automatically by the service, so there is no setting for it.
    The model is only offered in a few US regions, so the region is part of the config and validated.
    The values are validated when the config is created, so invalid settings fail early."""

    reasoning_effort: Optional[Literal["none", "low", "medium", "high", "xhigh"]] = Field(
        description = (
            "How long the model reasons before answering. none skips reasoning and is the fastest, "
            "medium is a good balance, high and xhigh are for hard problems. None leaves the choice to the model."
        ),
        default = "medium"
    )
    max_output_tokens: int = Field(
        description = (
            "Upper bound on the number of tokens generated in one response, reasoning included. The response is "
            "streamed, so large values do not hit request timeouts. The model supports up to 128000."
        ),
        default = 64000,
        gt = 0,
        le = 128000
    )
    aws_region: Literal["us-east-1", "us-east-2", "us-west-2"] = Field(
        description = (
            "AWS region whose Bedrock endpoint receives the requests. GPT-5.4 is only offered in us-east-1, us-east-2 and us-west-2 "
            "on this endpoint, so the region from aws configure is not used."
        ),
        default = "us-east-2"
    )
