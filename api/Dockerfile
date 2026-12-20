FROM python:3.12-slim

# XGBoost ne aa system library joiye
RUN apt-get update && apt-get install -y libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# pehla libraries install (code badlo to pharithi install nahi thay)
COPY requirements.txt .
RUN pip install -r requirements.txt

# pachhi tamaro poro code
COPY . .

# pipeline aa folders ma files lakhe che
RUN mkdir -p artifacts/ingestion artifacts/validation artifacts/transformation artifacts/training artifacts/evaluation data/processed logs

ENV MPLBACKEND=Agg PYTHONUNBUFFERED=1

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]