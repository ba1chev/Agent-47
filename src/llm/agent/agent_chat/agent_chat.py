from src.llm.agent.agent_base import AgentBase
from src.llm.message.message_ai.message_ai import MessageAI
from src.llm.message.message_human.message_human import MessageHuman


class AgentChat(AgentBase[MessageHuman, MessageAI]):
    """The simplest agent, it only passes the conversation between a human and a model.
    Every message from the human and every reply from the model is added to the context.
    The model is chosen from outside, so the same agent can be tried with any chat model.
    It uses no tools and no long term memory, which makes it a baseline for other strategies.
    For now the model receives only the latest message, because models do not take a whole conversation yet."""

    def invoke(self, input: MessageHuman) -> MessageAI:
        self._context.update(input)
        response = self._model.invoke(input)
        self._context.update(response)
        return response

    def clone(self) -> AgentChat:
        return AgentChat(
            self._system_prompt, self._project_instructions, self._tool_descriptions,
            self._config.model_copy(deep = True), self._model.clone()
        )
