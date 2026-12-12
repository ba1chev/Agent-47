from fastapi import APIRouter, HTTPException

from src.llm.model.model_type import ModelType
from src.llm.agent.agent_type import AgentType
from src.llm.agent.agent_base import AgentBase
from src.srv.request.request_chat import RequestChat
from src.srv.response.response_chat import ResponseChat
from src.llm.agent.agent_factory.agent_factory import AgentFactory
from src.llm.model.model_factory.model_factory import ModelFactory
from src.llm.message.message_human.message_human import MessageHuman
from src.llm.message.message_system.message_system import MessageSystem
from src.llm.model.model_ollama.model_ollama_type import ModelTypeOllama
from src.llm.model.model_bedrock.model_bedrock_openai.model_bedrock_openai_type import ModelTypeBedrockOpenAI
from src.llm.model.model_bedrock.model_bedrock_anthropic.model_bedrock_anthropic_type import ModelTypeBedrockAnthropic

SYSTEM_PROMPT = "You are a helpful assistant. Answer clearly and briefly."
MODELS: dict[str, ModelType] = {
    type.value: type for type in [*ModelTypeOllama, *ModelTypeBedrockAnthropic, *ModelTypeBedrockOpenAI]
    if type is not ModelTypeOllama.MODEL_QWEN_3_EMBEDDING_0_6B
}
agents: dict[str, AgentBase] = dict()
router = APIRouter(prefix = "/api")


@router.get("/models")
def get_models() -> list[str]:
    return list(MODELS)


@router.post("/chat")
def chat(request: RequestChat) -> ResponseChat:
    if request.model not in MODELS:
        raise HTTPException(status_code = 400, detail = f"Unknown model: {request.model}")
    if request.conversation_id not in agents:
        agents[request.conversation_id] = AgentFactory().create(
            AgentType.AGENT_CHAT, MessageSystem(content = SYSTEM_PROMPT),
            ModelFactory().create(MODELS[request.model])
        )
    try:
        response = agents[request.conversation_id].invoke(MessageHuman(content = request.message))
        return ResponseChat(reply = response.content)
    except Exception as error:
        raise HTTPException(status_code = 502, detail = f"{type(error).__name__}: {error}")
