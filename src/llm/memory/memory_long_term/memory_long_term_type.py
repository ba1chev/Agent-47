from enum import Enum
from src.llm.memory.memory_type import MemoryType


class MemoryTypeLongTerm(MemoryType, Enum):
    """Lists the long term memories that can be created.
    Each member maps to one concrete subclass of MemoryLongTermBase.
    Being a subclass of MemoryType, its values tell the top level factory to use the long term factory.
    Adding a new long term memory means adding a member here, a memory class and a factory case.
    The values are plain strings, so they read well in logs and saved settings."""

    MEMORY_SQLITE = "sqlite"
