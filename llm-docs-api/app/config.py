"""Configuración de la aplicación, leída de variables de entorno."""

import os
from dataclasses import dataclass, field
from functools import lru_cache


@dataclass(frozen=True)
class Settings:
    """Valores por defecto pensados para ejecutar todo en local con Ollama."""

    ollama_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_URL", "http://localhost:11434")
    )
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "llama3.2:3b"))
    embed_model: str = field(
        default_factory=lambda: os.getenv("EMBED_MODEL", "nomic-embed-text")
    )
    db_path: str = field(default_factory=lambda: os.getenv("DB_PATH", "data/app.db"))
    # Cuántos fragmentos de documentos se pasan al modelo como contexto.
    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "3")))
    request_timeout: float = field(
        default_factory=lambda: float(os.getenv("REQUEST_TIMEOUT", "120"))
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
