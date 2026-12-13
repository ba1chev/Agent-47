from json import dumps

from src.llm.message.message_base import MessageBase
from src.llm.message.message_ai.message_ai import MessageAI
from src.llm.message.message_tool.message_tool import MessageTool
from src.llm.context.context_failure.context_failure_base import ContextFailureBase
from src.llm.context.context_failure.context_failure_detector.context_failure_detector_type import ContextFailureDetectorType
from src.llm.context.context_failure.context_failure_detector.context_failure_detector_base import ContextFailureDetectorBase
from src.llm.context.context_failure.context_failure_content_poisoning.context_failure_content_poisoning import ContextFailureContentPoisoning


class ContextFailureDetectorContentPoisoning(ContextFailureDetectorBase):
    """Finds content poisoning through two cheap signals that need no model.
    The first is a tool call that failed, once the AI has already answered after it, so the failed attempt only adds noise.
    The second is an AI message that repeats an earlier one, the same text or the same tool calls, which points to a loop.
    How many identical AI messages are allowed before it reports a loop is passed to its constructor as max_repeats.
    Every reported AI message comes with the results of its tool calls, so removing them never leaves a result without its call."""

    def __init__(self, max_repeats: int = 1) -> None:
        super().__init__()
        self._max_repeats: int = max_repeats

    def get_type(self) -> ContextFailureDetectorType:
        return ContextFailureDetectorType.CONTENT_POISONING

    def detect(self, messages: list[MessageBase]) -> list[ContextFailureBase]:
        self._trace.start(f"Looking for failed tool calls and repeats in {len(messages)} messages", max_repeats = self._max_repeats)
        failures = self._detect_failed_tool_calls(messages) + self._detect_repeats(messages)
        self._trace.end(f"Found {len(failures)} poisoning failures", failures = failures)
        return failures

    def clone(self) -> ContextFailureDetectorContentPoisoning:
        return ContextFailureDetectorContentPoisoning(self._max_repeats)

    def _detect_failed_tool_calls(self, messages: list[MessageBase]) -> list[ContextFailureBase]:
        failures = list()
        for message in messages:
            if not isinstance(message, MessageAI) or not message.tool_calls:
                continue
            results = self._get_tool_results(message, messages)
            if not any(result.is_error for result in results):
                continue
            last = max(messages.index(result) for result in results)
            if not any(isinstance(later, MessageAI) for later in messages[last + 1:]):
                continue
            failures.append(ContextFailureContentPoisoning(
                message_ids = [message.id, *(result.id for result in results)],
                description = f"A tool call failed and the AI has already moved on: {[result.content for result in results if result.is_error]}"
            ))
        return failures

    def _detect_repeats(self, messages: list[MessageBase]) -> list[ContextFailureBase]:
        failures = list()
        counts: dict[str, int] = dict()
        for message in messages:
            if not isinstance(message, MessageAI):
                continue
            key = self._get_key(message)
            if not key:
                continue
            counts[key] = counts.get(key, 0) + 1
            if counts[key] > self._max_repeats:
                failures.append(ContextFailureContentPoisoning(
                    message_ids = [message.id, *(result.id for result in self._get_tool_results(message, messages))],
                    description = f"The AI repeated the same message {counts[key]} times, which points to a loop."
                ))
        return failures

    @staticmethod
    def _get_tool_results(message: MessageAI, messages: list[MessageBase]) -> list[MessageTool]:
        ids = {call.id for call in message.tool_calls}
        return [other for other in messages if isinstance(other, MessageTool) and other.tool_call_id in ids]

    @staticmethod
    def _get_key(message: MessageAI) -> str:
        calls = sorted(f"{call.name}{dumps(call.arguments, sort_keys = True)}" for call in message.tool_calls)
        return " ".join(message.content.lower().split()) + "".join(calls)
