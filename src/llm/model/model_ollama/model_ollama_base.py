from time import perf_counter
from typing import Callable, Optional
from langchain_ollama.chat_models import ChatOllama
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage, HumanMessage, SystemMessage, message_chunk_to_message

from src.llm.tool.tool_base import ToolBase
from src.llm.model.model_base import ModelBase
from src.llm.model.model_config import ModelConfig
from src.llm.message.message_base import MessageBase
from src.llm.message.message_ai.message_ai import MessageAI
from src.llm.message.message_tool.message_tool import MessageTool
from src.llm.message.message_human.message_human import MessageHuman
from src.llm.message.message_ai.message_ai_usage import MessageAIUsage
from src.llm.message.message_system.message_system import MessageSystem
from src.llm.message.message_ai.message_ai_tool_call import MessageAIToolCall


class ModelOllamaBase(ModelBase[
    list[MessageBase], MessageAI
]):
    """Common base for every chat model that runs on a local Ollama server.
    It implements the whole call, so a concrete model only says which model it is and which config it uses.
    The conversation is converted to LangChain messages, sent through ChatOllama and the reply is converted back.
    Tools are bound to the client in the OpenAI function format, and a previous reply is sent back in its original form.
    The reply is always streamed, every piece of text goes to on_text as it arrives and the pieces are merged into the whole reply.
    The models must already be pulled into Ollama and the server must be running."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)

    def invoke(self, input: list[MessageBase], tools: Optional[list[ToolBase]] = None,
            on_text: Optional[Callable[[str], None]] = None) -> MessageAI:
        self._trace.start(f"Sending {len(input)} messages to {self.get_type().value}", model = self.get_type(), messages = input, tools = tools, config = self._config, streaming = on_text is not None)
        client = ChatOllama(
            model = self.get_type().value,
            temperature = self._config.temperature,
            top_p = self._config.top_p,
            top_k = self._config.top_k,
            num_predict = self._config.max_output_tokens,
            num_ctx = self._config.max_input_tokens
        )
        if tools:
            client = client.bind_tools([{"type": "function", "function": {
                "name": tool.get_type().value,
                "description": tool.get_description(),
                "parameters": tool.get_input_type().model_json_schema()
            }} for tool in tools])
        start = perf_counter()
        chunks = list()
        for chunk in client.stream([self._to_ollama(message) for message in input]):
            if on_text is not None and isinstance(chunk.content, str) and chunk.content:
                on_text(chunk.content)
            chunks.append(chunk)
        response = message_chunk_to_message(sum(chunks[1:], chunks[0]))
        usage = response.usage_metadata or dict()
        output = MessageAI(
            content = response.content if isinstance(response.content, str) else "",
            tool_calls = [MessageAIToolCall(id = call["id"] or "", name = call["name"], arguments = call["args"]) for call in response.tool_calls],
            thinking = response.additional_kwargs.get("reasoning_content"),
            model = self.get_type().value,
            stop_reason = response.response_metadata.get("done_reason"),
            usage = MessageAIUsage(
                input_tokens = usage.get("input_tokens", 0),
                output_tokens = usage.get("output_tokens", 0),
                latency_ms = round((perf_counter() - start) * 1000)
            ),
            raw = response
        )
        self._trace.end(f"Replied in {output.usage.latency_ms} ms with {output.usage.output_tokens} output tokens", output = output)
        return output

    @staticmethod
    def _to_ollama(message: MessageBase) -> BaseMessage:
        match message:
            case MessageSystem():
                return SystemMessage(content = message.content)
            case MessageHuman():
                return HumanMessage(content = message.content)
            case MessageAI() if isinstance(message.raw, AIMessage):
                return message.raw
            case MessageAI():
                return AIMessage(
                    content = message.content,
                    tool_calls = [{"id": call.id, "name": call.name, "args": call.arguments} for call in message.tool_calls]
                )
            case MessageTool():
                return ToolMessage(
                    content = message.content,
                    tool_call_id = message.tool_call_id,
                    status = "error" if message.is_error else "success"
                )
            case _:
                raise ValueError(f"Unsupported message: {type(message).__name__}")
