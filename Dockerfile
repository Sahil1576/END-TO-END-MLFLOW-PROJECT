# Python version tamari venv jevi j rakho (pandas 3.x ne Python 3.11+ joiye)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

# xgboost ne OpenMP library (libgomp) joiye, slim image ma hoti nathi
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies pehla copy karo, jethi code badlo to pip install no layer cache thi skip thay
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Root user ni jagya e normal user
RUN useradd --create-home --uid 1000 appuser

COPY . .

# Pipeline files write kare che, etle aa folders hova j joiye
RUN mkdir -p artifacts/ingestion artifacts/validation artifacts/transformation \
             artifacts/training artifacts/evaluation \
             data/raw data/processed logs /mlflow \
    && chown -R appuser:appuser /app /mlflow

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/openapi.json', timeout=4)" || exit 1

# 1 worker j rakho: train lock ane model reload process ni andar che
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]