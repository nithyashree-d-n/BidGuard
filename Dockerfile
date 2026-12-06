FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10

WORKDIR /app

# Create non-root user for runtime
RUN useradd --create-home --shell /bin/bash bidguard

# Copy project metadata and source first for package installation
COPY pyproject.toml README.md ./
COPY src/ ./src/

RUN pip install --upgrade pip && \
    pip install .

COPY data/ ./data/
COPY .streamlit/ ./.streamlit/
RUN chown -R bidguard:bidguard /app

USER bidguard

# 8501: Streamlit UI | 8000: FastMCP Streamable HTTP
EXPOSE 8501 8000

# Default to Streamlit UI; override CMD to run the FastMCP server:
#   python -m bidguard.mcp_server.server --transport streamable-http --host 0.0.0.0 --port 8000
#   python -m bidguard.mcp_server.server --transport stdio
CMD ["streamlit", "run", "src/bidguard/ui/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
