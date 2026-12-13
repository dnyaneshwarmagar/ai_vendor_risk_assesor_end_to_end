# Single production image for API, worker, and Streamlit UI (different compose commands).
# Data plane is cloud: Neon, Upstash, Qdrant Cloud, Groq, Tavily (via env).
FROM python:3.12-slim
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY assessor ./assessor
COPY app ./app
COPY rag_core ./rag_core
COPY data/policies ./data/policies
COPY data/requirements.yaml ./data/requirements.yaml
COPY data/gold_set_real.json ./data/gold_set_real.json
COPY data/vendor_official_seeds.json ./data/vendor_official_seeds.json

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app
ENV LLM_PROVIDER=groq
ENV SEARCH_PROVIDER=tavily

EXPOSE 8000 8501
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
