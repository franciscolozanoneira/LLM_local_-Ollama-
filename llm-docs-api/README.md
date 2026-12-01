# LLM Docs API

API REST en Python que permite **hacer preguntas a tus propios documentos** usando un modelo de lenguaje que se ejecuta en local con [Ollama](https://ollama.com). Es un ejemplo sencillo de **RAG** (recuperación aumentada): en lugar de confiar en lo que el modelo "recuerda", se buscan los fragmentos más relevantes de los documentos y se le pasan como contexto.

Proyecto personal para practicar: integración de LLM desde código, diseño de APIs con FastAPI, SQL, pruebas automatizadas y Docker.

## Cómo funciona

```
POST /documents                         POST /ask
      │                                      │
 trocear el texto                  embedding de la pregunta
      │                                      │
 embedding de cada trozo (Ollama)   buscar los trozos más parecidos
      │                             (similitud del coseno)
 guardar en SQLite                           │
                                    prompt = instrucciones + contexto + pregunta
                                             │
                                    respuesta del LLM (Ollama) + fuentes
```

- **Embedding**: vector numérico que representa el significado de un texto. Textos parecidos dan vectores parecidos.
- **Similitud del coseno**: mide cuánto se parecen dos vectores (1 = muy parecidos, 0 = nada en común).

## Estructura

```
app/
  main.py        Endpoints de FastAPI y dependencias
  rag.py         Trocear texto, similitud del coseno, construir el prompt
  llm_client.py  Cliente HTTP de Ollama (generate y embed)
  database.py    Acceso a SQLite (documentos, fragmentos, historial)
  schemas.py     Modelos de entrada/salida (Pydantic)
  config.py      Configuración por variables de entorno
tests/           Tests con pytest (usan un LLM falso, no necesitan Ollama)
docs/            Documentos de ejemplo (energía solar, eólica, eficiencia)
scripts/         Script para cargar los documentos de ejemplo
```

## Puesta en marcha (local)

Requisitos: Python 3.11+ y [Ollama](https://ollama.com/download) instalado.

```bash
# 1. Descargar los modelos (una sola vez)
ollama pull llama3.2:3b          # modelo que responde
ollama pull nomic-embed-text     # modelo de embeddings

# 2. Instalar dependencias
python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

# 3. Arrancar la API (documentación interactiva en http://localhost:8000/docs)
uvicorn app.main:app --reload

# 4. Cargar los documentos de ejemplo (en otra terminal)
python scripts/cargar_documentos.py
```

## Con Docker

```bash
docker compose up --build
# en otra terminal, descargar los modelos dentro del contenedor de Ollama:
docker compose exec ollama ollama pull llama3.2:3b
docker compose exec ollama ollama pull nomic-embed-text
python scripts/cargar_documentos.py
```

## Endpoints

| Método | Ruta         | Descripción                                             |
|--------|--------------|---------------------------------------------------------|
| GET    | `/health`    | Comprueba que la API está viva                          |
| POST   | `/documents` | Añade un documento (`title`, `content`)                 |
| GET    | `/documents` | Lista los documentos y su número de fragmentos          |
| POST   | `/ask`       | Pregunta a los documentos; devuelve respuesta y fuentes |
| GET    | `/history`   | Últimas preguntas respondidas (`?limit=20`)             |

Ejemplo:

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "¿Cómo funciona la energía solar fotovoltaica?"}'
```

Códigos de error: `400` si aún no hay documentos, `422` si los datos no son válidos, `503` si Ollama no responde.

## Tests

```bash
pytest
```

Los tests sustituyen el cliente de Ollama por un `FakeLLM` (inyección de dependencias de FastAPI), así que son rápidos y no necesitan ningún modelo. Cubren el troceado de texto, la similitud del coseno, la recuperación, todos los endpoints y los casos de error. Se ejecutan también en GitHub Actions en cada push.

## Configuración

Variables de entorno opcionales:

| Variable      | Por defecto              | Para qué sirve                          |
|---------------|--------------------------|-----------------------------------------|
| `OLLAMA_URL`  | `http://localhost:11434` | Dirección del servidor Ollama           |
| `LLM_MODEL`   | `llama3.2:3b`            | Modelo que genera las respuestas        |
| `EMBED_MODEL` | `nomic-embed-text`       | Modelo que calcula los embeddings       |
| `DB_PATH`     | `data/app.db`            | Ruta de la base de datos SQLite         |
| `TOP_K`       | `3`                      | Fragmentos que se pasan como contexto   |

## Decisiones de diseño

- **SQLite con `sqlite3` y sin ORM**: es un proyecto pequeño y así se ve el SQL de forma explícita.
- **Embeddings guardados como JSON y similitud en Python puro**: suficiente para pocos documentos y mucho más fácil de entender que una base de datos vectorial.
- **Cliente de Ollama aislado en `llm_client.py`**: si se cambia de servidor (vLLM, Hugging Face...), solo se toca ese archivo.
- **Sin streaming**: la respuesta llega completa de una vez, para mantenerlo simple.

## Limitaciones y posibles mejoras

- El troceado corta por número de caracteres, no por frases o párrafos.
- La búsqueda compara con todos los fragmentos; con muchos documentos habría que usar una base de datos vectorial (por ejemplo pgvector o Chroma).
- Si se cambia el modelo de embeddings, hay que volver a cargar los documentos (los vectores antiguos ya no serían compatibles).
- No hay autenticación ni endpoint para borrar documentos.
- La calidad de la respuesta depende del modelo; un modelo pequeño puede equivocarse aunque el contexto sea correcto.
