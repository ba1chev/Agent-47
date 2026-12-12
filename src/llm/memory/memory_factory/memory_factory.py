from src.llm.memory.memory_type import MemoryType
from src.llm.memory.memory_base import MemoryBase
from src.llm.context.context_window import ContextWindow
from src.llm.memory.memory_factory.memory_factory_base import MemoryFactoryBase
from src.llm.memory.memory_long_term.memory_long_term_type import MemoryTypeLongTerm
from src.llm.memory.memory_short_term.memory_short_term_type import MemoryTypeShortTerm
from src.llm.memory.memory_long_term.memory_long_term_factory.memory_long_term_factory import MemoryLongTermFactory
from src.llm.memory.memory_short_term.memory_short_term_factory.memory_short_term_factory import MemoryShortTermFactory


class MemoryFactory(MemoryFactoryBase):
    """Top level factory and the single entry point for creating any memory in the sandbox.
    It does not build memories itself but hands the request to the factory of the right kind.
    The kind is recognised by the enum subclass that the requested type belongs to.
    Supporting a new kind of memory means adding a case here that delegates to its factory.
    An unknown type raises an error instead of silently returning nothing."""

    def create(self, type: MemoryType, context_window: ContextWindow) -> MemoryBase:
        match type:
            case MemoryTypeShortTerm():
                return MemoryShortTermFactory().create(type, context_window)
            case MemoryTypeLongTerm():
                return MemoryLongTermFactory().create(type)
            case _:
                raise ValueError(f"Unsupported memory type: {type}")
