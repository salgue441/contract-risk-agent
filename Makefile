.PHONY: install test lint typecheck check ingest ask eval run up
install:
	pip install -e ".[dev]" --break-system-packages

test:
	pytest

lint:
	ruff check src tests

typecheck:
	mypy

check: lint typecheck test

ingest:
	python -m riskagent.cli ingest

ask:
	python -m riskagent.cli ask "$(Q)"

eval:
	python -m riskagent.cli eval

run:
	uvicorn riskagent.api.server:app_from_env --factory --reload

up:
	docker compose up --build
