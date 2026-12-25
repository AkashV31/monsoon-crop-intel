# One image, two targets:
#   runtime  - API + dashboard (no PyTorch; serving never imports it)
#   pipeline - adds CPU PyTorch to rebuild data and models (Phases 1, 3, 4)
FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY common ./common
COPY ingestion ./ingestion
COPY pipelines ./pipelines
COPY models ./models
COPY text2sql ./text2sql
COPY app ./app
COPY monitoring ./monitoring
RUN pip install ".[app]"
COPY config ./config
COPY .streamlit ./.streamlit
COPY sql ./sql
COPY docs/results ./docs/results
# Import the code from /app (where config/, sql/ and data/ live), not the copy pip put in site-packages:
# `streamlit run app/dashboard.py` does not put /app on sys.path, so without this the dashboard
# resolved PROJECT_ROOT to site-packages and could not find config/settings.yaml.
ENV PYTHONPATH=/app
RUN useradd --create-home appuser && mkdir -p data logs models/artifacts && chown -R appuser /app
USER appuser
EXPOSE 8000 8501

FROM runtime AS pipeline
USER root
RUN pip install "torch>=2.3" --index-url https://download.pytorch.org/whl/cpu
USER appuser
