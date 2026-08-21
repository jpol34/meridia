FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir ".[dashboard]"

EXPOSE 8501

ENTRYPOINT ["python", "-m", "transitforge.dashboard.entrypoint"]
