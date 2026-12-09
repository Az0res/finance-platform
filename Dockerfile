FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY pyproject.toml README.md ./
COPY config ./config
COPY platform_core ./platform_core
COPY research ./research
COPY app ./app
COPY worker ./worker
COPY notebooks ./notebooks

RUN pip install --upgrade pip && \
    pip install -e ".[ui,research]"

EXPOSE 8501

CMD ["streamlit", "run", "app/main.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
