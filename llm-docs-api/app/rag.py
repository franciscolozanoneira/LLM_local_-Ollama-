"""Lógica de RAG (recuperación aumentada) en Python puro, fácil de leer y de probar.

Idea: 1) partir los documentos en fragmentos, 2) convertir cada fragmento en un
vector (embedding), 3) ante una pregunta, buscar los fragmentos más parecidos y
4) dárselos al modelo como contexto para que responda basándose en ellos.
"""

import math


def split_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Parte un texto en fragmentos de ~chunk_size caracteres con solapamiento.

    El solapamiento evita perder el sentido de una frase que cae justo en el corte.
    """
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size debe ser > 0 y overlap debe ser menor que chunk_size")

    text = " ".join(text.split())  # normaliza espacios y saltos de línea
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Similitud del coseno: 1 = misma dirección, 0 = nada en común."""
    if len(a) != len(b):
        raise ValueError("Los vectores deben tener la misma longitud")
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (norm_a * norm_b)


def find_relevant_chunks(
    question_embedding: list[float], chunks: list[dict], top_k: int = 3
) -> list[tuple[float, dict]]:
    """Devuelve los top_k fragmentos más parecidos a la pregunta, con su puntuación."""
    scored = [(cosine_similarity(question_embedding, c["embedding"]), c) for c in chunks]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored[:top_k]


def build_prompt(question: str, context_chunks: list[str]) -> str:
    """Construye el prompt: instrucciones + contexto recuperado + pregunta."""
    context = "\n\n".join(f"- {chunk}" for chunk in context_chunks)
    return (
        "Eres un asistente que responde en español usando SOLO el contexto dado. "
        "Si la respuesta no está en el contexto, di que no lo sabes.\n\n"
        f"Contexto:\n{context}\n\n"
        f"Pregunta: {question}\n"
        "Respuesta:"
    )
