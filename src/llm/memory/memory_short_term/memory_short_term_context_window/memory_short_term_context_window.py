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
        self._context_window: ContextWindow = context_window

    def get_messages(self) -> list[MessageBase]:
        return self._context_window.get_messages()

    def clone(self) -> MemoryShortTermContextWindow:
        return MemoryShortTermContextWindow(self._context_window)
