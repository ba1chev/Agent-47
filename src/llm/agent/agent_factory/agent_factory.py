from src.llm.tool.tool_type import ToolType
from src.llm.agent.agent_type import AgentType
from src.llm.agent.agent_base import AgentBase
from src.llm.model.model_base import ModelBase
from src.llm.agent.agent_config import AgentConfig
from src.llm.agent.agent_chat.agent_chat import AgentChat
from src.llm.agent.agent_code.agent_code import AgentCode
from src.llm.tool.tool_factory.tool_factory import ToolFactory
from src.llm.message.message_system.message_system import MessageSystem
from src.llm.agent.agent_factory.agent_factory_base import AgentFactoryBase


class AgentFactory(AgentFactoryBase):
    """Default factory for all agents in the sandbox.
    The requested AgentType member selects which agent class is instantiated.
    Each agent is created with the given system prompt and model, a default config and the tools it needs.
    Supporting a new agent means adding a case here for its member.
    An unknown type raises an error instead of silently returning nothing."""

    def create(self, type: AgentType, system_prompt: MessageSystem, model: ModelBase) -> AgentBase:
        match type:
            case AgentType.AGENT_CHAT:
                return AgentChat(system_prompt, None, list(), AgentConfig(), model)
            case AgentType.AGENT_CODE:
                return AgentCode(system_prompt, None, [ToolFactory().create(ToolType.TOOL_INTERPRETER)], AgentConfig(), model)
            case _:
                raise ValueError(f"Unsupported agent type: {type}")
