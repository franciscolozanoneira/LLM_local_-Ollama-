"""Fixtures de pytest: un LLM falso y una base de datos temporal.

Los tests no necesitan Ollama: sustituimos el cliente real por `FakeLLM`.
"""

import pytest
from fastapi.testclient import TestClient

from app.database import Database
from app.llm_client import LLMError
from app.main import app, get_db, get_llm

KEYWORDS = ["solar", "eólica", "agua"]


class FakeLLM:
    """Embeddings = cuántas veces aparece cada palabra clave. Determinista y sin red."""

    def __init__(self):
        self.last_prompt = None
        self.fail = False

    def embed(self, text: str) -> list[float]:
        if self.fail:
            raise LLMError("Ollama caído")
        lowered = text.lower()
        return [float(lowered.count(word)) for word in KEYWORDS]

    def generate(self, prompt: str) -> str:
        if self.fail:
            raise LLMError("Ollama caído")
        self.last_prompt = prompt
        return "Respuesta de prueba"


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def client(tmp_path, fake_llm):
    db = Database(str(tmp_path / "test.db"))
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_llm] = lambda: fake_llm
    yield TestClient(app)
    app.dependency_overrides.clear()
