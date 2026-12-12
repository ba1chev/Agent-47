from typing import Any

from src.llm.message.message_type import MessageType
from src.llm.message.message_base import MessageBase
from src.llm.message.message_ai.message_ai import MessageAI
from src.llm.message.message_tool.message_tool import MessageTool
from src.llm.message.message_human.message_human import MessageHuman
from src.llm.message.message_system.message_system import MessageSystem
from src.llm.message.message_factory.message_factory_base import MessageFactoryBase


class MessageFactory(MessageFactoryBase):
    """Default factory that rebuilds any message from plain data.
    The type field of the data selects which message class is validated and returned.
    Missing optional fields get their defaults, so short data like a type and a content is enough.
    Supporting a new kind of message means adding a member to MessageType and a case here.
    An unknown type raises an error instead of silently returning nothing."""

    def create(self, data: dict[str, Any]) -> MessageBase:
        type = MessageType(data.get("type"))
        data = {**data, "type": type}
        match type:
            case MessageType.SYSTEM:
                return MessageSystem.model_validate(data)
            case MessageType.HUMAN:
                return MessageHuman.model_validate(data)
            case MessageType.AI:
                return MessageAI.model_validate(data)
            case MessageType.TOOL:
                return MessageTool.model_validate(data)
            case _:
                raise ValueError(f"Unsupported message type: {data.get('type')}")
