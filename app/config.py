"""Application settings, read from the environment (pydantic-settings)."""

from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: str = "fake"
    llm_model: str = "fake-model"
    max_tokens: int = 1024

settings = Settings()