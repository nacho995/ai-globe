"""Application settings, read from the environment (pydantic-settings)."""

from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: str = "fake"
    llm_model: str = "fake-model"
    max_tokens: int = 1024
    rag_top_k: int = 3
    retriever: str = "lexical"      # which Retriever adapter the factory builds
    system_prompt: str = (
        "Eres un guia que descubre sitios. Dada la peticion del usuario, "
        "sugieres lugares concretos y explicas por que encajan. "
        "Responde en espanol, cercano y practico."
    )

settings = Settings()