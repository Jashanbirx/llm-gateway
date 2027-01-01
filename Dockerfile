FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH="/app/.venv/bin:$PATH" FASTEMBED_CACHE_PATH=/app/models
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-default-groups
# Bake the embedding model in, so a new pod starts without downloading anything.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"
COPY gateway ./gateway
COPY gateway.yaml ./
RUN useradd --system gateway && chown -R gateway /app/models
USER gateway
EXPOSE 8080
CMD ["uvicorn", "--factory", "gateway.app:create_app", "--host", "0.0.0.0", "--port", "8080", "--no-access-log", "--timeout-graceful-shutdown", "30"]
