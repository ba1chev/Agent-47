from src.llm.message.message_base import MessageBase
from src.llm.context.context_failure.context_failure_base import ContextFailureBase
from src.llm.context.context_failure.context_failure_detector.context_failure_detector_type import ContextFailureDetectorType
from src.llm.context.context_failure.context_failure_detector.context_failure_detector_base import ContextFailureDetectorBase
from src.llm.context.context_failure.context_failure_content_distraction.context_failure_content_distraction import ContextFailureContentDistraction


class ContextFailureDetectorContentDistraction(ContextFailureDetectorBase):
    """Finds content distraction by counting how many tokens the context uses.
    When the context grows past the limit, the model starts to focus on the history instead of the task.
    The limit is passed to its constructor as max_tokens.
    Tokens are estimated as a quarter of the characters, the same way the context window counts them.
    It is the cheapest detector, because it needs no model and only looks at the length of the messages."""

    def __init__(self, max_tokens: int = 4800) -> None:
        super().__init__()
        self._max_tokens: int = max_tokens

    def get_type(self) -> ContextFailureDetectorType:
        return ContextFailureDetectorType.CONTENT_DISTRACTION

    def detect(self, messages: list[MessageBase]) -> list[ContextFailureBase]:
        self._trace.start(f"Counting the tokens of {len(messages)} messages against the limit of {self._max_tokens}")
        tokens = sum(len(message.content) // 4 for message in messages)
        if tokens <= self._max_tokens:
            self._trace.end(f"No distraction, the context uses {tokens} tokens")
            return list()
        failures = [ContextFailureContentDistraction(
            description = f"The context uses {tokens} tokens, more than the limit of {self._max_tokens}."
        )]
        self._trace.end(f"Found a distraction, the context uses {tokens} tokens", failures = failures)
        return failures

    def clone(self) -> ContextFailureDetectorContentDistraction:
        return ContextFailureDetectorContentDistraction(self._max_tokens)
