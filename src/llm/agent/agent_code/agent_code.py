from src.llm.agent.agent_base import AgentBase
from src.llm.message.message_ai.message_ai import MessageAI
from src.llm.message.message_human.message_human import MessageHuman


class AgentCode(AgentBase[MessageHuman, MessageAI]):
    """An agent that solves tasks by writing and running code with its tools.
    After every reply that asks for tools, it runs them, adds the results to the context and calls the model again.
    The turn ends with the first reply that asks for no tools, which is returned to the human.
    The policies of the context run before every model call, so failed attempts can be cleaned up during the turn.
    The number of model calls in one turn is limited by the config, so the agent cannot loop forever."""

    def invoke(self, input: MessageHuman) -> MessageAI:
        self._context.update(input)
        for _ in range(self._config.max_tool_rounds):
            self._context.apply_policies()
            response = self._model.invoke(self._short_term_memory.get_messages(), self._tools)
            self._context.update(response)
            if not response.tool_calls:
                return response
            for message in self._execute_tools(response):
                self._context.update(message)
        raise RuntimeError(f"The agent stopped after {self._config.max_tool_rounds} model calls without a final answer.")

    def clone(self) -> AgentCode:
        return AgentCode(
            self._system_prompt, self._project_instructions, [tool.clone() for tool in self._tools],
            self._config.model_copy(deep = True), self._model.clone()
        )
