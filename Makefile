.PHONY: setup test lint fmt up down data seed

setup:            ## install dependencies into .venv
	uv sync

test:             ## run the test suite
	uv run pytest

lint:             ## static checks
	uv run ruff check .
	uv run ruff format --check .

fmt:              ## auto-format
	uv run ruff format .
	uv run ruff check --fix .

up:               ## start local services (Neo4j for now)
	docker compose up -d

down:
	docker compose down

data:             ## build all demo data from scratch (Stage 1)
	uv run python -m trial_ops_copilot.data.ctgov
	uv run python -m trial_ops_copilot.ctms.seed
	uv run python -m trial_ops_copilot.data.ich

seed:             ## rebuild only the CTMS from the committed snapshot
	uv run python -m trial_ops_copilot.ctms.seed
