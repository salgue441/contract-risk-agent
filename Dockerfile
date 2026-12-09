FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# Set EXTRAS=embeddings to bake the multilingual embedding model dependency into the image.
ARG EXTRAS=""
COPY pyproject.toml ./
COPY src ./src
RUN pip install ".${EXTRAS:+[$EXTRAS]}"

COPY config ./config
COPY data ./data

EXPOSE 8000
CMD ["uvicorn", "riskagent.api.server:app_from_env", "--factory", "--host", "0.0.0.0", "--port", "8000"]
