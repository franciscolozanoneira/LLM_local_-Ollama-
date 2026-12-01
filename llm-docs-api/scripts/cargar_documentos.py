"""Sube a la API todos los .txt de la carpeta docs/ (uno por documento).

Uso:  python scripts/cargar_documentos.py [carpeta]
La URL de la API se puede cambiar con la variable API_URL.
"""

import os
import sys
from pathlib import Path

import httpx

API_URL = os.getenv("API_URL", "http://localhost:8000")


def main() -> None:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "docs")
    files = sorted(folder.glob("*.txt"))
    if not files:
        sys.exit(f"No hay archivos .txt en {folder}/")

    for path in files:
        title = path.stem.replace("_", " ").capitalize()
        response = httpx.post(
            f"{API_URL}/documents",
            json={"title": title, "content": path.read_text(encoding="utf-8")},
            timeout=120,
        )
        response.raise_for_status()
        data = response.json()
        print(f"OK  {data['title']}: {data['num_chunks']} fragmento(s)")


if __name__ == "__main__":
    main()
