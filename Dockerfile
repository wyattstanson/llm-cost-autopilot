FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml .
RUN pip install --no-cache-dir -e ".[dev]" 2>/dev/null || pip install --no-cache-dir -e .

COPY . .

RUN python -m scripts.train_classifier

EXPOSE 8080

CMD ["uvicorn", "autopilot.api.main:app", "--host", "0.0.0.0", "--port", "8080"]
