# Image for the app services: MCP action server and the agent (langgraph dev).
FROM python:3.13-slim
RUN pip install --no-cache-dir uv==0.9.*
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY langgraph.json ./
RUN uv sync --frozen --no-dev
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1
