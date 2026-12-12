from abc import ABC, abstractmethod

from src.llm.agent.agent_type import AgentType
from src.llm.agent.agent_base import AgentBase
from src.llm.model.model_base import ModelBase
from src.llm.message.message_system.message_system import MessageSystem


class AgentFactoryBase(ABC):
    """Common interface for objects that build agent instances.
    It turns an AgentType into a ready to use implementation of AgentBase.
    The system prompt and the model are passed in, because they are what changes most between experiments.
    Everything else, such as the agent config, gets its default value.
    Subclasses must implement create and decide how each agent type is built."""

    @abstractmethod
    def create(self, type: AgentType, system_prompt: MessageSystem, model: ModelBase) -> AgentBase:
        raise NotImplementedError("Must be implemented")
