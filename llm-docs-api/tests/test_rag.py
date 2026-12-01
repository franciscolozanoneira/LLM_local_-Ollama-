import pytest

from app import rag


def test_split_text_short_text_is_one_chunk():
    assert rag.split_text("Hola mundo") == ["Hola mundo"]


def test_split_text_long_text_overlaps():
    text = "a" * 120
    chunks = rag.split_text(text, chunk_size=50, overlap=10)
    assert [len(c) for c in chunks] == [50, 50, 40]
    # Los últimos 10 caracteres de un fragmento son los primeros del siguiente.
    assert chunks[0][-10:] == chunks[1][:10]


def test_split_text_normalizes_whitespace():
    assert rag.split_text("uno\n\n  dos \t tres") == ["uno dos tres"]


def test_split_text_rejects_invalid_params():
    with pytest.raises(ValueError):
        rag.split_text("texto", chunk_size=10, overlap=10)


def test_cosine_similarity_basic_cases():
    assert rag.cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert rag.cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert rag.cosine_similarity([0, 0], [1, 1]) == 0.0


def test_cosine_similarity_rejects_different_lengths():
    with pytest.raises(ValueError):
        rag.cosine_similarity([1, 2], [1, 2, 3])


def test_find_relevant_chunks_orders_by_score_and_limits():
    chunks = [
        {"text": "lejano", "embedding": [0.0, 1.0]},
        {"text": "cercano", "embedding": [1.0, 0.1]},
        {"text": "medio", "embedding": [1.0, 1.0]},
    ]
    result = rag.find_relevant_chunks([1.0, 0.0], chunks, top_k=2)
    assert [chunk["text"] for _, chunk in result] == ["cercano", "medio"]


def test_build_prompt_contains_question_and_context():
    prompt = rag.build_prompt("¿Qué es la energía solar?", ["fragmento A", "fragmento B"])
    assert "¿Qué es la energía solar?" in prompt
    assert "fragmento A" in prompt and "fragmento B" in prompt
