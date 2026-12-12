from src.llm.context.context import Context
from src.llm.message.message_base import MessageBase


class ContextWindow:
    """The part of a context that fits into the token limit of a model.
    It only reads the context and never changes it, so nothing is lost when a message falls out of the window.
    The fixed messages are always kept, and the history is filled from the newest message back until the limit is reached.
    Finding failures such as distraction is left to the detectors of the context.
    Tokens are estimated as a quarter of the characters, which is close enough for comparing strategies."""

    def __init__(self, context: Context, max_tokens: int) -> None:
        self._context: Context = context
        self._max_tokens: int = max_tokens

    def count_tokens(self) -> int:
        return self._count_tokens(self._context.get_messages())

    def get_messages(self) -> list[MessageBase]:
        fixed = self._context.get_fixed_messages()
        budget = self._max_tokens - self._count_tokens(fixed)
        history = list()
        for message in reversed(self._context.get_history()):
            budget -= self._count_tokens([message])
            if budget < 0:
                break
            history.append(message)
        return fixed + history[::-1]

    @staticmethod
    def _count_tokens(messages: list[MessageBase]) -> int:
        return sum(len(message.content) // 4 for message in messages)
