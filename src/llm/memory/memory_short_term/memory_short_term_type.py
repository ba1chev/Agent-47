from enum import Enum
from src.llm.memory.memory_type import MemoryType


class MemoryTypeShortTerm(MemoryType, Enum):
    """Lists the short term memories that can be created.
    Each member maps to one concrete subclass of MemoryShortTermBase.
    Being a subclass of MemoryType, its values tell the top level factory to use the short term factory.
    Adding a new short term memory means adding a member here, a memory class and a factory case.
    The values are plain strings, so they read well in logs and saved settings."""

    MEMORY_CONTEXT_WINDOW = "context_window"
