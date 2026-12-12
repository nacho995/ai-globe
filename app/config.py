"""Application settings, read from the environment (pydantic-settings)."""

from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: str = "fake"
    llm_model: str = "fake-model"
    max_tokens: int = 1024
    rag_top_k: int = 3
    retriever: str = "lexical"      # which Retriever adapter the factory builds
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_min_score: float = 0.3
    geocoder_provider: str = "nominatim"
    system_prompt: str = (
        "Eres un guia que descubre sitios. Dada la peticion del usuario, "
        "sugieres lugares concretos y explicas por que encajan. "
        "Responde en espanol, cercano y practico."
    )
    anthropic_api_key: str | None = None

settings = Settings()