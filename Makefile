.PHONY: setup test test-kg lint fmt up down data seed kg kg-refresh rag rag-search eval-rag ask smoke mcp up-all agent chat copilot-mcp eval

setup:            ## install dependencies into .venv
	uv sync

test:             ## run the test suite
	uv run pytest

test-kg:          ## also run Neo4j integration tests (WIPES the graph at NEO4J_TEST_URI)
	NEO4J_TEST_URI=bolt://localhost:7687 uv run pytest

lint:             ## static checks
	uv run ruff check .
	uv run ruff format --check .

fmt:              ## auto-format
	uv run ruff format .
	uv run ruff check --fix .

up:               ## start local services (Neo4j for now)
	docker compose up -d --wait

up-all:           ## start Neo4j + the app services in Docker (MCP server on :8001)
	docker compose --profile app up -d --build --wait

down:
	docker compose --profile app down

data:             ## build all demo data from scratch (Stage 1)
	uv run python -m trial_ops_copilot.data.ctgov
	uv run python -m trial_ops_copilot.ctms.seed
	uv run python -m trial_ops_copilot.data.ich

seed:             ## rebuild only the CTMS from the committed snapshot
	uv run python -m trial_ops_copilot.ctms.seed

kg:               ## (re)load the Knowledge Graph into Neo4j from the snapshot + CTMS
	uv run python -m trial_ops_copilot.kg.loader

kg-refresh:       ## refresh only CRA assignments and site status from the CTMS
	uv run python -m trial_ops_copilot.kg.loader --dynamic-only

rag:              ## (re)build the RAG index (SOPs + ICH E6) into data/index
	uv run python -m trial_ops_copilot.rag build

rag-search:       ## try the retriever: make rag-search Q="How often should sites be visited?"
	uv run python -m trial_ops_copilot.rag search "$(Q)"

eval-rag:         ## retrieval eval (hit@k, recall, MRR per mode) -> evals/reports/
	uv run python -m trial_ops_copilot.rag.evaluate

ask:              ## ask the knowledge subgraph: make ask Q="Who is the backup CRA of site 0006?"
	uv run python -m trial_ops_copilot.knowledge "$(Q)"

smoke:            ## live end-to-end test (Claude + Neo4j + RAG); costs a few API calls
	LIVE_SMOKE=1 uv run pytest tests/test_knowledge_live.py -v

mcp:              ## run the MCP action server on the host: http://localhost:8001/mcp
	uv run python -m trial_ops_copilot.mcp_actions

agent:            ## LangGraph dev server for Agent Chat UI: http://localhost:2024 (graph "copilot")
	uv run langgraph dev --no-browser

chat:             ## chat with the copilot in the terminal (needs `make mcp` running)
	uv run python -m trial_ops_copilot.agent

copilot-mcp:      ## the copilot as an MCP server for VS Code: http://localhost:8002/mcp (Stage 8)
	uv run python -m trial_ops_copilot.copilot_mcp

eval:             ## end-to-end eval of the agent (needs `make mcp`; costs API calls) -> evals/results/
	uv run python -m trial_ops_copilot.agent.evaluate $(ARGS)
