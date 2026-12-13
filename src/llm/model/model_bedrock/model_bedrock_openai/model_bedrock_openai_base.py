from time import perf_counter
from json import dumps, loads
from openai import OpenAI, omit
from typing import Any, Callable, Optional
from aws_bedrock_token_generator import provide_token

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


class ModelBedrockOpenAIBase(ModelBedrockBase):
    """Common base for every OpenAI model served through AWS Bedrock.
    It implements the whole call through the OpenAI SDK with the Responses API on the OpenAI compatible endpoint of Bedrock.
    System messages become the instructions, tools become function tools, and tool calls and results become function call items.
    A short lived Bedrock token is generated from the AWS credentials on every call, so no API key is stored.
    The reply is always streamed, and every text delta goes to on_text before the final response is converted.
    Their settings differ from other vendors, for example reasoning effort instead of thinking effort."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)

    def invoke(self, input: list[MessageBase], tools: Optional[list[ToolBase]] = None,
            on_text: Optional[Callable[[str], None]] = None) -> MessageAI:
        self._trace.start(f"Sending {len(input)} messages to {self.get_type().value}", model = self.get_type(), messages = input, tools = tools, config = self._config, streaming = on_text is not None)
        client = OpenAI(
            api_key = provide_token(region = self._config.aws_region),
            base_url = f"https://bedrock-mantle.{self._config.aws_region}.api.aws/openai/v1"
        )
        instructions = "\n\n".join(message.content for message in input if isinstance(message, MessageSystem))
        start = perf_counter()
        with client.responses.stream(
            model = self.get_type().value,
            max_output_tokens = self._config.max_output_tokens,
            reasoning = {"effort": self._config.reasoning_effort} if self._config.reasoning_effort else omit,
            instructions = instructions or omit,
            tools = [{
                "type": "function",
                "name": tool.get_type().value,
                "description": tool.get_description(),
                "parameters": tool.get_input_type().model_json_schema()
            } for tool in tools] if tools else omit,
            input = [item for message in input if not isinstance(message, MessageSystem) for item in self._to_openai(message)]
        ) as stream:
            for event in stream:
                if on_text is not None and event.type == "response.output_text.delta":
                    on_text(event.delta)
            response = stream.get_final_response()
        if response.status != "completed":
            raise RuntimeError(f"{self.get_type().value} did not complete the response: {response.status} {response.incomplete_details}")
        cached = response.usage.input_tokens_details.cached_tokens if response.usage.input_tokens_details else 0
        output = MessageAI(
            content = response.output_text,
            tool_calls = [MessageAIToolCall(id = item.call_id, name = item.name, arguments = loads(item.arguments)) for item in response.output if item.type == "function_call"],
            thinking = "".join(part.text for item in response.output if item.type == "reasoning" for part in item.summary) or None,
            model = self.get_type().value,
            stop_reason = response.status,
            usage = MessageAIUsage(
                input_tokens = response.usage.input_tokens - cached,
                output_tokens = response.usage.output_tokens,
                cache_read_tokens = cached,
                latency_ms = round((perf_counter() - start) * 1000)
            ),
            raw = response
        )
        self._trace.end(f"Replied in {output.usage.latency_ms} ms with {output.usage.output_tokens} output tokens", output = output)
        return output

    @staticmethod
    def _to_openai(message: MessageBase) -> list[dict[str, Any]]:
        match message:
            case MessageHuman():
                return [{"role": "user", "content": message.content}]
            case MessageAI():
                text = [{"role": "assistant", "content": message.content}] if message.content else list()
                calls = [{"type": "function_call", "call_id": call.id, "name": call.name, "arguments": dumps(call.arguments)} for call in message.tool_calls]
                return text + calls
            case MessageTool():
                return [{"type": "function_call_output", "call_id": message.tool_call_id, "output": message.content}]
            case _:
                raise ValueError(f"Unsupported message: {type(message).__name__}")
