from typing import Optional

from src.message.message_base import MessageBase
from src.context.context_config import ContextConfig
from src.message.message_ai.message_ai import MessageAI
from src.message.message_tool.message_tool import MessageTool
from src.message.message_human.message_human import MessageHuman
from src.message.message_system.message_system import MessageSystem
from src.context.context_failure.context_failure_manager import ContextFailureManager


class Context:
    def __init__(self, system_prompt: MessageSystem, 
            project_instructions: Optional[list[MessageSystem]],
            tool_descriptions: Optional[list[MessageSystem]]) -> None:
        self._system_prompt: MessageSystem = system_prompt
        self._project_instructions: Optional[list[MessageSystem]] = project_instructions
        self._tool_descriptions: Optional[list[MessageSystem]] = tool_descriptions

        self._message_history: list[MessageBase] = list()
        self._tool_results: Optional[list[MessageTool]] = list()
        self._context_failure_manager: ContextFailureManager = ContextFailureManager(
            ContextConfig()
        )

        def apply_policies(self) -> bool:
            pass

        def update(self) -> bool:
            pass
    