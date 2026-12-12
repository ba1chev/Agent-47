from src.llm.model.model_type import ModelType
from src.llm.model.model_base import ModelBase
from src.llm.model.model_ollama.model_ollama_type import ModelTypeOllama
from src.llm.model.model_factory.model_factory_base import ModelFactoryBase
from src.llm.model.model_bedrock.model_bedrock_type import ModelTypeBedrock
from src.llm.model.model_ollama.model_ollama_factory.model_ollama_factory import ModelOllamaFactory
from src.llm.model.model_bedrock.model_bedrock_factory.model_bedrock_factory import ModelBedrockFactory


class ModelFactory(ModelFactoryBase):
    """Top level factory and the single entry point for creating any model in the sandbox.
    It does not build models itself but hands the request to the factory of the right provider.
    The provider is recognised by the enum subclass that the requested type belongs to.
    Supporting a new provider means adding a case here that delegates to its factory.
    An unknown type raises an error instead of silently returning nothing."""

    def create(self, type: ModelType) -> ModelBase:
        match type:
            case ModelTypeOllama():
                return ModelOllamaFactory().create(type)
            case ModelTypeBedrock():
                return ModelBedrockFactory().create(type)
            case _:
                raise ValueError(f"Unsupported model type: {type}")
