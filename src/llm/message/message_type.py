from enum import Enum


class MessageType(Enum):
    """Identifies who a message in a conversation comes from.
    Every message class fixes its own member, so a stored message always knows which class it belongs to.
    The message factory uses it to rebuild the right class from plain data such as JSON.
    The values are plain strings, so they read well when a conversation is saved or logged.
    The names follow the usual roles of a chat: system, human, ai and tool."""

    SYSTEM = "system"
    HUMAN = "human"
    AI = "ai"
    TOOL = "tool"
