from src.llm.context.context import Context
from src.llm.trace.trace_type import TraceType
from src.llm.message.message_base import MessageBase
from src.llm.trace.trace_factory.trace_factory import TraceFactory
from src.llm.trace.trace_context.trace_context import TraceContext


class ContextWindow:
    """The part of a context that fits into the token limit of a model.
    It only reads the context and never changes it, so nothing is lost when a message falls out of the window.
    The fixed messages are always kept, and the history is filled from the newest message back until the limit is reached.
    Finding failures such as distraction is left to the detectors of the context.
    Tokens are estimated as a quarter of the characters, which is close enough for comparing strategies.
    Its trace records how many messages fit every time the window is read, and get_trace returns it."""

    def __init__(self, context: Context, max_tokens: int) -> None:
        self._trace: TraceContext = TraceFactory().create(TraceType.TRACE_CONTEXT)
        self._trace.start(f"Creating the context window of {max_tokens} tokens")
        self._context: Context = context
        self._max_tokens: int = max_tokens
        self._trace.end("The context window is ready")

    def get_trace(self) -> TraceContext:
        return self._trace

    def count_tokens(self) -> int:
        return self._count_tokens(self._context.get_messages())

    def get_messages(self) -> list[MessageBase]:
        self._trace.start(f"Fitting the context into {self._max_tokens} tokens")
        fixed = self._context.get_fixed_messages()
        budget = self._max_tokens - self._count_tokens(fixed)
        history = list()
        for message in reversed(self._context.get_history()):
            budget -= self._count_tokens([message])
            if budget < 0:
                break
            history.append(message)
        messages = fixed + history[::-1]
        self._trace.end(
            f"Kept {len(history)} of {len(self._context.get_history())} history messages and {len(fixed)} fixed messages, "
            f"about {self._count_tokens(messages)} tokens",
            dropped = [message.id for message in self._context.get_history() if message not in history]
        )
        return messages

    @staticmethod
    def _count_tokens(messages: list[MessageBase]) -> int:
        return sum(len(message.content) // 4 for message in messages)
