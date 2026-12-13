from src.llm.message.message_base import MessageBase
from src.llm.context.context_window import ContextWindow
from src.llm.memory.memory_short_term.memory_short_term_base import MemoryShortTermBase


class MemoryShortTermContextWindow(MemoryShortTermBase):
    """Short term memory that is a thin wrapper around a context window.
    The agent remembers exactly what fits into the window, nothing more and nothing less.
    All the work, from keeping the fixed messages to dropping the oldest history, is done by the window.
    A clone shares the same window, because the window only reads the context and keeps no state of its own.
    It is built by the short term factory from MemoryTypeShortTerm.MEMORY_CONTEXT_WINDOW."""

    def __init__(self, context_window: ContextWindow) -> None:
        super().__init__()
        self._trace.start("Wrapping the context window as the short term memory")
        self._context_window: ContextWindow = context_window
        self._trace.end("The short term memory is ready")

    def get_messages(self) -> list[MessageBase]:
        self._trace.start("Recalling the messages that fit into the context window")
        messages = self._context_window.get_messages()
        self._trace.end(f"Recalled {len(messages)} messages for the model")
        return messages

    def clone(self) -> MemoryShortTermContextWindow:
        return MemoryShortTermContextWindow(self._context_window)
