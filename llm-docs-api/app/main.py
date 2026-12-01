"""API REST: carga documentos y responde preguntas sobre ellos con un LLM local."""

from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException, Query

from app import rag
from app.config import Settings, get_settings
from app.database import Database
from app.llm_client import LLMError, OllamaClient
from app.schemas import (
    AnswerOut,
    DocumentCreate,
    DocumentOut,
    QueryOut,
    QuestionIn,
    Source,
)

app = FastAPI(
    title="LLM Docs API",
    description="Pregunta a tus documentos usando un modelo de lenguaje local (Ollama).",
    version="1.0.0",
)


# ---- dependencias (en los tests se sustituyen por versiones falsas) ----------


@lru_cache
def get_db() -> Database:
    return Database(get_settings().db_path)


def get_llm(settings: Settings = Depends(get_settings)) -> OllamaClient:
    return OllamaClient(
        settings.ollama_url, settings.llm_model, settings.embed_model, settings.request_timeout
    )


# ---- endpoints ------------------------------------------------------------------


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/documents", response_model=DocumentOut, status_code=201)
def create_document(
    payload: DocumentCreate,
    db: Database = Depends(get_db),
    llm: OllamaClient = Depends(get_llm),
):
    """Parte el documento en fragmentos, calcula sus embeddings y los guarda."""
    chunks = rag.split_text(payload.content)
    try:
        embedded = [(chunk, llm.embed(chunk)) for chunk in chunks]
    except LLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    document_id = db.add_document(payload.title, embedded)
    return db.get_document(document_id)


@app.get("/documents", response_model=list[DocumentOut])
def list_documents(db: Database = Depends(get_db)):
    return db.list_documents()


@app.post("/ask", response_model=AnswerOut)
def ask(
    payload: QuestionIn,
    db: Database = Depends(get_db),
    llm: OllamaClient = Depends(get_llm),
    settings: Settings = Depends(get_settings),
):
    """Busca los fragmentos más relevantes y se los pasa al modelo como contexto."""
    stored_chunks = db.get_all_chunks()
    if not stored_chunks:
        raise HTTPException(
            status_code=400, detail="No hay documentos cargados. Añade uno con POST /documents."
        )

    try:
        question_embedding = llm.embed(payload.question)
        best = rag.find_relevant_chunks(question_embedding, stored_chunks, settings.top_k)
        prompt = rag.build_prompt(payload.question, [chunk["text"] for _, chunk in best])
        answer = llm.generate(prompt)
    except LLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    db.save_query(payload.question, answer)
    sources = [
        Source(document_title=chunk["title"], text=chunk["text"], score=round(score, 3))
        for score, chunk in best
    ]
    return AnswerOut(answer=answer, sources=sources)


@app.get("/history", response_model=list[QueryOut])
def history(limit: int = Query(20, ge=1, le=100), db: Database = Depends(get_db)):
    """Últimas preguntas respondidas, de más reciente a más antigua."""
    return db.list_queries(limit)
