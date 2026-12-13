from typing import Optional

from src.llm.trace.trace_type import TraceType
from src.llm.trace.trace_base import TraceBase
from src.llm.message.message_base import MessageBase
from src.llm.context.context_config import ContextConfig
from src.llm.trace.trace_factory.trace_factory import TraceFactory
from src.llm.trace.trace_context.trace_context import TraceContext
from src.llm.message.message_system.message_system import MessageSystem
from src.llm.context.context_failure.context_failure_manager import ContextFailureManager
from src.llm.context.context_failure.context_failure_policy.context_failure_policy_base import ContextFailurePolicyBase
from src.llm.context.context_failure.context_failure_detector.context_failure_detector_base import ContextFailureDetectorBase


class Context:
    """Everything a model sees during one conversation.
    It keeps the fixed parts, the system prompt and the project instructions, apart from the growing history.
    New messages, including tool results, are added to the history through update.
    apply_policies lets the detectors from the config look for failures and the policies clean up the history.
    The fixed parts are never touched by the policies, so the model always keeps its instructions.
    Its trace records every update and every run of the policies, and get_traces adds the traces of its messages and of the detectors and operations from its config."""

    def __init__(self, system_prompt: MessageSystem,
            project_instructions: Optional[list[MessageSystem]] = None,
            config: Optional[ContextConfig] = None) -> None:
        self._trace: TraceContext = TraceFactory().create(TraceType.TRACE_CONTEXT)
        self._trace.start("Creating the context", system_prompt = system_prompt, project_instructions = project_instructions, config = config)
        self._system_prompt: MessageSystem = system_prompt
        self._project_instructions: list[MessageSystem] = project_instructions or list()
        self._config: ContextConfig = config or ContextConfig()

        self._message_history: list[MessageBase] = list()
        self._trace.end(
            f"The context is ready with {len(self.get_fixed_messages())} fixed messages and the config: "
            f"{', '.join(type(value).__name__ for value in dict(self._config).values() if value is not None) or 'nothing enabled'}"
        )

    def get_traces(self) -> list[TraceBase]:
        values = dict(self._config).values()
        return [
            self._trace,
            *[message.get_trace() for message in self.get_messages()],
            *[value.get_trace() for value in values if isinstance(value, ContextFailureDetectorBase)],
            *[operation.get_trace() for value in values if isinstance(value, ContextFailurePolicyBase) for operation in value.operations]
        ]

    def update(self, message: MessageBase) -> None:
        self._trace.start(f"Adding the {message.type.value} message to the history", message = message)
        self._message_history.append(message)
        self._trace.end(f"The history has {len(self._message_history)} messages")

    def apply_policies(self) -> bool:
        self._trace.start(f"Applying the policies to {len(self._message_history)} history messages", config = self._config)
        messages = ContextFailureManager.manage(self._config, self.get_fixed_messages(), self._message_history)
        changed = messages != self._message_history
        self._trace.end(
            f"The history went from {len(self._message_history)} to {len(messages)} messages" if changed else "The history is unchanged",
            removed = [message.id for message in self._message_history if message not in messages]
        )
        self._message_history = messages
        return changed

    def get_fixed_messages(self) -> list[MessageBase]:
        return [self._system_prompt, *self._project_instructions]

    def get_history(self) -> list[MessageBase]:
        return list(self._message_history)

    def get_messages(self) -> list[MessageBase]:
        return self.get_fixed_messages() + self.get_history()
