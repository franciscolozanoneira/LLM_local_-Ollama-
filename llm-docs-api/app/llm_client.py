"""Cliente mínimo para hablar con un servidor Ollama (modelos en local)."""

import httpx


class LLMError(Exception):
    """El servidor de modelos no respondió o devolvió algo inesperado."""


class OllamaClient:
    def __init__(self, base_url: str, llm_model: str, embed_model: str, timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.llm_model = llm_model
        self.embed_model = embed_model
        self.timeout = timeout

    def _post(self, path: str, payload: dict) -> dict:
        try:
            response = httpx.post(f"{self.base_url}{path}", json=payload, timeout=self.timeout)
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMError(f"No se pudo usar Ollama en {self.base_url}: {exc}") from exc

    def generate(self, prompt: str) -> str:
        """Pide al modelo que responda a un prompt (sin streaming, más simple)."""
        data = self._post(
            "/api/generate",
            {"model": self.llm_model, "prompt": prompt, "stream": False},
        )
        try:
            return data["response"].strip()
        except KeyError as exc:
            raise LLMError("Respuesta inesperada de Ollama en /api/generate") from exc

    def embed(self, text: str) -> list[float]:
        """Convierte un texto en un vector numérico (embedding)."""
        data = self._post("/api/embed", {"model": self.embed_model, "input": text})
        try:
            return data["embeddings"][0]
        except (KeyError, IndexError) as exc:
            raise LLMError("Respuesta inesperada de Ollama en /api/embed") from exc
