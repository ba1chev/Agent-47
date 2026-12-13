from typing import Callable, Optional

from src.llm.agent.agent_base import AgentBase
from src.llm.message.message_ai.message_ai import MessageAI
from src.llm.message.message_human.message_human import MessageHuman


class AgentChat(AgentBase[MessageHuman, MessageAI]):
    """The simplest agent, it only passes the conversation between a human and a model.
    Every message from the human and every reply from the model is added to the context.
    The model is chosen from outside, so the same agent can be tried with any chat model.
    Before every call the policies of the context clean up the history, and the model gets what fits into the context window.
    It makes a single model call per message and runs no tools, which makes it a baseline for other strategies.
    The reply is streamed to on_text while the model writes it, when the model can stream."""

    def invoke(self, input: MessageHuman, on_text: Optional[Callable[[str], None]] = None) -> MessageAI:
        self._trace.start("Answering the message", input = input)
        self._context.update(input)
        self._context.apply_policies()
        response = self._model.invoke(self._short_term_memory.get_messages(), self._tools, on_text)
        self._context.update(response)
        self._trace.end("The answer is ready", output = response)
        return response

    def clone(self) -> AgentChat:
        return AgentChat(
            self._system_prompt, self._project_instructions, [tool.clone() for tool in self._tools],
            self._config.model_copy(deep = True), self._model.clone()
        )
