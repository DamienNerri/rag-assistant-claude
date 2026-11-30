FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# OCR : Tesseract en français, et Poppler pour convertir les PDF en images
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        poppler-utils tesseract-ocr tesseract-ocr-fra \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Avant le code : l'installation reste en cache quand seul le code change
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Utilisateur non root ; var/ est le seul dossier où il écrit (journal d'audit)
RUN useradd --create-home --uid 10001 rag \
    && mkdir var && chown rag:rag var

# Code seulement : documents, données, droits et comptes sont montés par docker compose
COPY main.py .
COPY app/ app/
COPY eval/ eval/
COPY scripts/ scripts/

USER rag
EXPOSE 8000
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
