from src.llm.context.context_window import ContextWindow
from src.llm.memory.memory_short_term.memory_short_term_type import MemoryTypeShortTerm
from src.llm.memory.memory_short_term.memory_short_term_base import MemoryShortTermBase
from src.llm.memory.memory_short_term.memory_short_term_factory.memory_short_term_factory_base import MemoryShortTermFactoryBase
from src.llm.memory.memory_short_term.memory_short_term_context_window.memory_short_term_context_window import MemoryShortTermContextWindow


class MemoryShortTermFactory(MemoryShortTermFactoryBase):
    """Default factory for all short term memories.
    The requested MemoryTypeShortTerm member selects which memory class is instantiated.
    Each memory is built on top of the context window it receives.
    Supporting a new short term memory means adding a case here for its member.
    An unknown type raises an error instead of silently returning nothing."""

    def create(self, type: MemoryTypeShortTerm, context_window: ContextWindow) -> MemoryShortTermBase:
        match type:
            case MemoryTypeShortTerm.MEMORY_CONTEXT_WINDOW:
                return MemoryShortTermContextWindow(context_window)
            case _:
                raise ValueError(f"Unsupported short term memory type: {type}")
