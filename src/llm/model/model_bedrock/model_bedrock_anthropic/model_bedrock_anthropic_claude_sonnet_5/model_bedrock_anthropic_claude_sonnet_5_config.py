from pydantic import Field
from typing import Literal, Optional

from src.llm.model.model_config import ModelConfig


class ModelBedrockAnthropicClaudeSonnet5Config(ModelConfig):
    """Settings for Claude Sonnet 5 served through AWS Bedrock.
    Claude does not accept sampling parameters such as temperature, so the main control is effort.
    Thinking is adaptive and always on, and the model decides how much to think based on effort and the task.
    Prompt caching reuses the processed start of the prompt between calls to save time and cost.
    The values are validated when the config is created, so invalid settings fail early."""

    effort: Optional[Literal["low", "medium", "high", "xhigh", "max"]] = Field(
        description = (
            "How much the model thinks and how many tokens it spends overall. low suits chat and simple tasks, "
            "high is the default and a good balance, xhigh and max are for hard coding and agentic work. "
            "None leaves the choice to the model's own default."
        ),
        default = "high"
    )
    max_output_tokens: int = Field(
        description = (
            "Upper bound on the number of tokens generated in one response, thinking included. The response is "
            "streamed, so large values do not hit request timeouts. The model supports up to 128000."
        ),
        default = 64000,
        gt = 0,
        le = 128000
    )
    prompt_caching: bool = Field(
        description = (
            "Cache the processed prompt so the next call that starts with the same content reads it from cache. "
            "Cached reads are much cheaper and faster. Prompts shorter than the model minimum are not cached."
        ),
        default = True
    )
    aws_region: Optional[str] = Field(
        description = (
            "AWS region whose Bedrock endpoint receives the requests, for example eu-central-1. "
            "None takes the region configured with aws configure. It must be an EU region, because the model is called through its EU inference profile."
        ),
        default = None
    )
