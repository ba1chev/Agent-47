from pydantic import BaseModel, Field

from src.llm.context.context_config import ContextConfig


class AgentConfig(BaseModel):
    """Settings that are shared by every agent.
    They describe how the agent keeps its context, not how the model behind it samples.
    The context config holds the policies that clean up the history when failures are found.
    The token limit and the threshold shape the context window that the short term memory is built on.
    Concrete agents can extend it with settings of their own."""

    context: ContextConfig = Field(
        description = "Policies that decide how the context reacts to failures.",
        default_factory = ContextConfig
    )
    max_context_tokens: int = Field(
        description = "Token limit of the context window, the most the agent sends to the model at once.",
        default = 6000,
        gt = 0
    )
    distraction_threshold: float = Field(
        description = "Share of the token limit above which the context window reports a distraction failure.",
        default = 0.8,
        gt = 0,
        le = 1
    )
