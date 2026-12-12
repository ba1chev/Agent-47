from typing import Optional

from src.llm.message.message_base import MessageBase
from src.llm.context.context_config import ContextConfig
from src.llm.message.message_system.message_system import MessageSystem
from src.llm.context.context_failure.context_failure_base import ContextFailureBase
from src.llm.context.context_failure.context_failure_manager import ContextFailureManager


class Context:
    """Everything a model sees during one conversation.
    It keeps the fixed parts, the system prompt, the project instructions and the tool descriptions, apart from the growing history.
    New messages, including tool results, are added to the history through update.
    When failures are found, apply_policies lets the policies from the config clean up the history.
    The fixed parts are never touched by the policies, so the model always keeps its instructions."""

    def __init__(self, system_prompt: MessageSystem,
            project_instructions: Optional[list[MessageSystem]] = None,
            tool_descriptions: Optional[list[MessageSystem]] = None,
            config: Optional[ContextConfig] = None) -> None:
        self._system_prompt: MessageSystem = system_prompt
        self._project_instructions: list[MessageSystem] = project_instructions or list()
        self._tool_descriptions: list[MessageSystem] = tool_descriptions or list()
        self._config: ContextConfig = config or ContextConfig()

        self._message_history: list[MessageBase] = list()

    def update(self, message: MessageBase) -> None:
        self._message_history.append(message)

    def apply_policies(self, failures: list[ContextFailureBase]) -> bool:
        messages = ContextFailureManager.manage(self._config, self._message_history, failures)
        changed = messages != self._message_history
        self._message_history = messages
        return changed

    def get_fixed_messages(self) -> list[MessageBase]:
        return [self._system_prompt, *self._project_instructions, *self._tool_descriptions]

    def get_history(self) -> list[MessageBase]:
        return list(self._message_history)

    def get_messages(self) -> list[MessageBase]:
        return self.get_fixed_messages() + self.get_history()
