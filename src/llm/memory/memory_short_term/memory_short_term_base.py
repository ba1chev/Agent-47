from src.llm.memory.memory_base import MemoryBase


class MemoryShortTermBase(MemoryBase):
    """Common base for every short term memory.
    Short term memory holds what the agent remembers from the current conversation.
    It is lost when the conversation ends, unlike long term memory.
    It groups the short term memories so the short term factory can return any of them under one type.
    Subclasses implement get_messages and clone."""
