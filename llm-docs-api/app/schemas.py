"""Modelos de entrada y salida de la API (validación automática con Pydantic)."""

from pydantic import BaseModel, ConfigDict, Field


class DocumentCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1)


class DocumentOut(BaseModel):
    id: int
    title: str
    created_at: str
    num_chunks: int


class QuestionIn(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=3, max_length=1000)


class Source(BaseModel):
    document_title: str
    text: str
    score: float


class AnswerOut(BaseModel):
    answer: str
    sources: list[Source]


class QueryOut(BaseModel):
    id: int
    question: str
    answer: str
    created_at: str
