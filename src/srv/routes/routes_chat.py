from queue import Queue
from typing import Iterator
from threading import Thread
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from src.llm.model.model_type import ModelType
from src.llm.agent.agent_type import AgentType
from src.llm.agent.agent_base import AgentBase
from src.srv.request.request_chat import RequestChat
from src.llm.trace.trace_manager import TraceManager
from src.srv.response.response_chat import ResponseChat
from src.llm.trace.trace_span.trace_span import TraceSpan
from src.llm.agent.agent_factory.agent_factory import AgentFactory
from src.llm.model.model_factory.model_factory import ModelFactory
from src.llm.message.message_human.message_human import MessageHuman
from src.llm.message.message_system.message_system import MessageSystem
from src.llm.model.model_ollama.model_ollama_type import ModelTypeOllama
from src.llm.model.model_bedrock.model_bedrock_openai.model_bedrock_openai_type import ModelTypeBedrockOpenAI
from src.llm.model.model_bedrock.model_bedrock_anthropic.model_bedrock_anthropic_type import ModelTypeBedrockAnthropic

SYSTEM_PROMPTS: dict[AgentType, str] = {
    AgentType.AGENT_CHAT: "You are a helpful assistant. Answer clearly and briefly.",
    AgentType.AGENT_CODE: "You are a careful software engineer. Solve tasks by writing and running code in your sandbox instead of guessing, check your results, and answer briefly."
}
MODELS: dict[str, ModelType] = {
    type.value: type for type in [*ModelTypeOllama, *ModelTypeBedrockAnthropic, *ModelTypeBedrockOpenAI]
    if type is not ModelTypeOllama.MODEL_QWEN_3_EMBEDDING_0_6B
}
agents: dict[str, AgentBase] = dict()
router = APIRouter(prefix = "/api")


@router.get("/models")
def get_models() -> list[str]:
    return list(MODELS)


@router.get("/agents")
def get_agents() -> list[str]:
    return [type.value for type in AgentType]


@router.get("/traces/{conversation_id}")
def get_traces(conversation_id: str) -> list[TraceSpan]:
    agent = agents.get(conversation_id)
    return TraceManager.manage(agent.get_traces()) if agent else list()


@router.post("/chat")
def chat(request: RequestChat) -> StreamingResponse:
    if request.model not in MODELS:
        raise HTTPException(status_code = 400, detail = f"Unknown model: {request.model}")
    if request.agent not in [type.value for type in AgentType]:
        raise HTTPException(status_code = 400, detail = f"Unknown agent: {request.agent}")
    if request.conversation_id not in agents:
        agents[request.conversation_id] = AgentFactory().create(
            AgentType(request.agent), MessageSystem(content = SYSTEM_PROMPTS[AgentType(request.agent)]),
            ModelFactory().create(MODELS[request.model])
        )
    events: Queue[ResponseChat | None] = Queue()
    Thread(target = answer, args = (agents[request.conversation_id], request.message, events), daemon = True).start()
    return StreamingResponse(stream(events), media_type = "application/x-ndjson")


def answer(agent: AgentBase, message: str, events: Queue[ResponseChat | None]) -> None:
    try:
        response = agent.invoke(MessageHuman(content = message), lambda text: events.put(ResponseChat(type = "text", text = text)))
        events.put(ResponseChat(type = "reply", text = response.content))
    except Exception as error:
        events.put(ResponseChat(type = "error", text = f"{type(error).__name__}: {error}"))
    events.put(None)


def stream(events: Queue[ResponseChat | None]) -> Iterator[str]:
    while (event := events.get()) is not None:
        yield event.model_dump_json() + "\n"
