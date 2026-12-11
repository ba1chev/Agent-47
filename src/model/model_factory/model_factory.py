from src.model.model_type import ModelType
from src.model.model_base import ModelBase
from src.model.model_ollama import ModelOllama
from src.model.model_config import ModelConfig
from src.model.model_factory.model_factory_base import ModelFactoryBase


class ModelFactory(ModelFactoryBase):
    """Default factory that builds every model provider supported by the sandbox.
    Each model it creates receives a ModelConfig with the default generation settings.
    The requested ModelType selects which provider class is instantiated.
    Supporting a new provider means adding a case here for its ModelType member.
    It is the one place to change when the default configuration of models needs to differ."""

    def create(self, type: ModelType) -> ModelBase:
        config = ModelConfig()
        match type:
            case ModelType.MODEL_OLLAMA:
                return ModelOllama(config)
            