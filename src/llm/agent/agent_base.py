from abc import ABC, abstractmethod
from typing import Generic, TypeVar, Optional

from src.llm.context.context import Context
from src.llm.model.model_base import ModelBase
from src.llm.agent.agent_config import AgentConfig
from src.llm.context.context_window import ContextWindow
from src.llm.memory.memory_factory.memory_factory import MemoryFactory
from src.llm.message.message_system.message_system import MessageSystem
from src.llm.memory.memory_long_term.memory_long_term_type import MemoryTypeLongTerm
from src.llm.memory.memory_long_term.memory_long_term_base import MemoryLongTermBase
from src.llm.memory.memory_short_term.memory_short_term_type import MemoryTypeShortTerm
from src.llm.memory.memory_short_term.memory_short_term_base import MemoryShortTermBase

TAgentInput = TypeVar("TAgentInput")
TAgentOutput = TypeVar("TAgentOutput")


class AgentBase(ABC, Generic[
    TAgentInput, TAgentOutput
]):
    """Common base for every agent in the sandbox.
    It builds the context of the agent from the system prompt, the project instructions and the tool descriptions.
    On top of the context it puts a context window, which the short term memory wraps.
    It also opens a long term memory, where the agent can keep messages beyond the current conversation.
    The model and everything the context was built from are kept, so subclasses can clone the agent without storing them again."""

    def __init__(self, system_prompt: MessageSystem, project_instructions: Optional[list[MessageSystem]],
            tool_descriptions: Optional[list[MessageSystem]], config: AgentConfig, model: ModelBase) -> None:
        memory_factory: MemoryFactory = MemoryFactory()
        self._system_prompt: MessageSystem = system_prompt
        self._project_instructions: Optional[list[MessageSystem]] = project_instructions
        self._tool_descriptions: Optional[list[MessageSystem]] = tool_descriptions
        self._config: AgentConfig = config
        self._model: ModelBase = model
        self._context: Context = Context(
            system_prompt, project_instructions,
            tool_descriptions, config.context
        )
        self._context_window: ContextWindow = ContextWindow(
            self._context, config.max_context_tokens, config.distraction_threshold
        )
        self._short_term_memory: MemoryShortTermBase = memory_factory.create(
            MemoryTypeShortTerm.MEMORY_CONTEXT_WINDOW, self._context_window
        )
        self._long_term_memory: MemoryLongTermBase = memory_factory.create(
            MemoryTypeLongTerm.MEMORY_SQLITE, self._context_window
        )

    @abstractmethod
    def invoke(self, input: TAgentInput) -> TAgentOutput:
        raise NotImplementedError("Must be implemented")

    @abstractmethod
    def clone(self) -> AgentBase:
        raise NotImplementedError("Must be implemented")
