SOLAR = {"title": "Energía solar", "content": "La energía solar usa paneles solar fotovoltaicos."}
EOLICA = {"title": "Energía eólica", "content": "La energía eólica usa aerogeneradores en parques eólica."}


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_create_and_list_documents(client):
    response = client.post("/documents", json=SOLAR)
    assert response.status_code == 201
    created = response.json()
    assert created["title"] == "Energía solar"
    assert created["num_chunks"] == 1

    listed = client.get("/documents").json()
    assert [d["id"] for d in listed] == [created["id"]]


def test_create_document_rejects_empty_content(client):
    response = client.post("/documents", json={"title": "Vacío", "content": "   "})
    assert response.status_code == 422


def test_ask_without_documents_returns_400(client):
    response = client.post("/ask", json={"question": "¿Qué es la energía solar?"})
    assert response.status_code == 400


def test_ask_returns_answer_with_most_relevant_source_first(client, fake_llm):
    client.post("/documents", json=EOLICA)
    client.post("/documents", json=SOLAR)

    response = client.post("/ask", json={"question": "¿Cómo funciona la energía solar?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Respuesta de prueba"
    assert body["sources"][0]["document_title"] == "Energía solar"
    # El contexto recuperado llega realmente al modelo.
    assert "paneles solar fotovoltaicos" in fake_llm.last_prompt


def test_ask_is_saved_in_history(client):
    client.post("/documents", json=SOLAR)
    client.post("/ask", json={"question": "¿Qué es la energía solar?"})
    client.post("/ask", json={"question": "¿Y los paneles solar?"})

    history = client.get("/history").json()
    assert [q["question"] for q in history] == ["¿Y los paneles solar?", "¿Qué es la energía solar?"]


def test_history_limit_is_validated(client):
    assert client.get("/history?limit=0").status_code == 422


def test_llm_down_returns_503_on_ask(client, fake_llm):
    client.post("/documents", json=SOLAR)
    fake_llm.fail = True
    response = client.post("/ask", json={"question": "¿Qué es la energía solar?"})
    assert response.status_code == 503


def test_llm_down_on_create_document_saves_nothing(client, fake_llm):
    fake_llm.fail = True
    response = client.post("/documents", json=SOLAR)
    assert response.status_code == 503
    fake_llm.fail = False
    assert client.get("/documents").json() == []
