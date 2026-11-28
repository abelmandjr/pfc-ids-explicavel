FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl && rm -rf /var/lib/apt/lists/*

WORKDIR /pfc
COPY requirements.txt .
RUN pip install -r requirements.txt

# Código. Os modelos e a base de dados entram por volumes (ver docker-compose.yml)
COPY src/ src/
COPY app/ app/
