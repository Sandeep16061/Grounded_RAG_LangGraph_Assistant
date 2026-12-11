# syntax=docker/dockerfile:1

FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN groupadd --system appuser && useradd --system --gid appuser --create-home appuser

FROM base AS api
COPY pyproject.toml README.md ./
COPY app ./app
COPY alembic ./alembic
COPY alembic.ini ./
RUN pip install --upgrade pip && pip install .
RUN mkdir -p /app/data/uploads /app/logs /home/appuser/.cache/huggingface && \
    chown -R appuser:appuser /app /home/appuser/.cache
USER appuser
EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000"]

FROM base AS frontend
RUN pip install --upgrade pip && \
    pip install "streamlit>=1.40.0" "httpx>=0.28.0" "python-dotenv>=1.0.0"
COPY frontend/streamlit_app.py ./frontend/streamlit_app.py
USER appuser
EXPOSE 8501
CMD ["streamlit", "run", "frontend/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
