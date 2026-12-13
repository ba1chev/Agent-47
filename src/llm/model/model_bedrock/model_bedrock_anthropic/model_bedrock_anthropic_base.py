from boto3 import Session
from time import perf_counter
from anthropic.types import Message
from typing import Any, Callable, Optional
from anthropic import AnthropicBedrock, omit

from src.llm.tool.tool_base import ToolBase
from src.llm.model.model_config import ModelConfig
from src.llm.message.message_base import MessageBase
from src.llm.message.message_ai.message_ai import MessageAI
from src.llm.message.message_tool.message_tool import MessageTool
from src.llm.message.message_human.message_human import MessageHuman
from src.llm.message.message_ai.message_ai_usage import MessageAIUsage
from src.llm.message.message_system.message_system import MessageSystem
from src.llm.model.model_bedrock.model_bedrock_base import ModelBedrockBase
from src.llm.message.message_ai.message_ai_tool_call import MessageAIToolCall


class ModelBedrockAnthropicBase(ModelBedrockBase):
    """Common base for every Anthropic Claude model served through AWS Bedrock.
    It implements the whole call through the Anthropic SDK and its dedicated Bedrock client.
    System messages become the system prompt, tools become tool definitions, and tool calls and results become tool use and tool result blocks.
    A previous reply of Claude is sent back exactly as it was received, so thinking blocks keep their signatures.
    The reply is always streamed, and every piece of text goes to on_text before the final message is converted.
    Their settings differ from other vendors, for example effort and prompt caching instead of sampling parameters."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)

    def invoke(self, input: list[MessageBase], tools: Optional[list[ToolBase]] = None,
            on_text: Optional[Callable[[str], None]] = None) -> MessageAI:
        self._trace.start(f"Sending {len(input)} messages to {self.get_type().value}", model = self.get_type(), messages = input, tools = tools, config = self._config, streaming = on_text is not None)
        client = AnthropicBedrock(
            aws_region = self._config.aws_region or Session().region_name
        )
        system = "\n\n".join(message.content for message in input if isinstance(message, MessageSystem))
        start = perf_counter()
        with client.messages.stream(
            model = self.get_type().value,
            max_tokens = self._config.max_output_tokens,
            output_config = {"effort": self._config.effort} if self._config.effort else omit,
            cache_control = {"type": "ephemeral"} if self._config.prompt_caching else omit,
            system = system or omit,
            tools = [{
                "name": tool.get_type().value,
                "description": tool.get_description(),
                "input_schema": tool.get_input_type().model_json_schema()
            } for tool in tools] if tools else omit,
            messages = [self._to_anthropic(message) for message in input if not isinstance(message, MessageSystem)]
        ) as stream:
            for text in stream.text_stream:
                if on_text is not None:
                    on_text(text)
            response = stream.get_final_message()
        if response.stop_reason == "refusal":
            raise RuntimeError(f"{self.get_type().value} declined the request: {response.stop_details}")
        output = MessageAI(
            content = "".join(block.text for block in response.content if block.type == "text"),
            tool_calls = [MessageAIToolCall(id = block.id, name = block.name, arguments = block.input) for block in response.content if block.type == "tool_use"],
            thinking = "".join(block.thinking for block in response.content if block.type == "thinking") or None,
            model = self.get_type().value,
            stop_reason = response.stop_reason,
            usage = MessageAIUsage(
                input_tokens = response.usage.input_tokens,
                output_tokens = response.usage.output_tokens,
                cache_read_tokens = response.usage.cache_read_input_tokens or 0,
                cache_write_tokens = response.usage.cache_creation_input_tokens or 0,
                latency_ms = round((perf_counter() - start) * 1000)
            ),
            raw = response
        )
        self._trace.end(f"Replied in {output.usage.latency_ms} ms with {output.usage.output_tokens} output tokens", output = output)
        return output

    @staticmethod
    def _to_anthropic(message: MessageBase) -> dict[str, Any]:
        match message:
            case MessageHuman():
                return {"role": "user", "content": message.content}
            case MessageAI() if isinstance(message.raw, Message):
                return {"role": "assistant", "content": message.raw.content}
            case MessageAI():
                text = [{"type": "text", "text": message.content}] if message.content else list()
                calls = [{"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments} for call in message.tool_calls]
                return {"role": "assistant", "content": text + calls}
            case MessageTool():
                return {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": message.tool_call_id, "content": message.content, "is_error": message.is_error}
                ]}
            case _:
                raise ValueError(f"Unsupported message: {type(message).__name__}")
