from src.llm.context.context import Context
from src.llm.message.message_base import MessageBase
from src.llm.context.context_failure.context_failure_base import ContextFailureBase
from src.llm.context.context_failure.context_failure_content_distraction.context_failure_content_distraction import ContextFailureContentDistraction


class ContextWindow:
    """The part of a context that fits into the token limit of a model.
    It only reads the context and never changes it, so nothing is lost when a message falls out of the window.
    The fixed messages are always kept, and the history is filled from the newest message back until the limit is reached.
    When the whole context grows past a share of the limit, it reports a content distraction failure.
    Tokens are estimated as a quarter of the characters, which is close enough for comparing strategies."""

    def __init__(self, context: Context, max_tokens: int, distraction_threshold: float = 0.8) -> None:
        self._context: Context = context
        self._max_tokens: int = max_tokens
        self._distraction_threshold: float = distraction_threshold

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

    def get_failures(self) -> list[ContextFailureBase]:
        tokens = self.count_tokens()
        if tokens <= self._max_tokens * self._distraction_threshold:
            return list()
        return [ContextFailureContentDistraction(
            description = f"The context uses {tokens} of {self._max_tokens} tokens."
        )]

    @staticmethod
    def _count_tokens(messages: list[MessageBase]) -> int:
        return sum(len(message.content) // 4 for message in messages)
