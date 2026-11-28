FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests
COPY .agents ./.agents

RUN pip install --no-cache-dir -e ".[dev]"

EXPOSE 8501

CMD ["python", "-m", "clinitrace", "audit-dataset"]
