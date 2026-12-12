from typing import Optional

from src.llm.model.model_base import ModelBase
from src.llm.agent.agent_base import AgentBase
from src.llm.agent.agent_config import AgentConfig
from src.llm.message.message_human.message_human import MessageHuman
from src.llm.message.message_system.message_system import MessageSystem


class AgentChat(AgentBase[str, str]):
    """The simplest agent, it only passes the conversation between a human and a model.
    Every message from the human and every reply from the model is added to the context.
    The model is chosen from outside, so the same agent can be tried with any chat model.
    It uses no tools and no long term memory, which makes it a baseline for other strategies.
    For now the model receives only the latest message, because models do not take a whole conversation yet."""

    def __init__(self, system_prompt: MessageSystem, project_instructions: Optional[list[MessageSystem]],
            tool_descriptions: Optional[list[MessageSystem]], config: AgentConfig, model: ModelBase) -> None:
        super().__init__(system_prompt, project_instructions, tool_descriptions, config)
        self._system_prompt: MessageSystem = system_prompt
        self._project_instructions: Optional[list[MessageSystem]] = project_instructions
        self._tool_descriptions: Optional[list[MessageSystem]] = tool_descriptions
        self._model: ModelBase = model

    def invoke(self, input: str) -> str:
        message = MessageHuman(content = input)
        self._context.update(message)
        response = self._model.invoke(message)
        self._context.update(response)
        return response.content

    def clone(self) -> AgentChat:
        return AgentChat(
            self._system_prompt, self._project_instructions, self._tool_descriptions,
            self._config.model_copy(deep = True), self._model.clone()
        )
