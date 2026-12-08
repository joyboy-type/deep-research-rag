FROM python:3.12-slim

WORKDIR /workspace

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY pyproject.toml ./
COPY app ./app
COPY api ./api
COPY core ./core
COPY agents ./agents
COPY mcp_servers ./mcp_servers
COPY eval ./eval

RUN pip install --no-cache-dir -e .

EXPOSE 8001

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
