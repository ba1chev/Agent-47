from src.llm.memory.memory_long_term.memory_long_term_type import MemoryTypeLongTerm
from src.llm.memory.memory_long_term.memory_long_term_base import MemoryLongTermBase
from src.llm.memory.memory_long_term.memory_long_term_sqlite.memory_long_term_sqlite import MemoryLongTermSQLite
from src.llm.memory.memory_long_term.memory_long_term_factory.memory_long_term_factory_base import MemoryLongTermFactoryBase


class MemoryLongTermFactory(MemoryLongTermFactoryBase):
    """Default factory for all long term memories.
    The requested MemoryTypeLongTerm member selects which memory class is instantiated.
    Each memory is created with its default settings, for example the default database file.
    Supporting a new long term memory means adding a case here for its member.
    An unknown type raises an error instead of silently returning nothing."""

    def create(self, type: MemoryTypeLongTerm) -> MemoryLongTermBase:
        match type:
            case MemoryTypeLongTerm.MEMORY_SQLITE:
                return MemoryLongTermSQLite()
            case _:
                raise ValueError(f"Unsupported long term memory type: {type}")
