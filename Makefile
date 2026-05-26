.PHONY: help install dev lint test up down logs bench bench-quick clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install:  ## Install runtime + dev deps into current venv
	pip install -e ".[dev]"

dev:  ## Run gateway locally (requires Redis on localhost:6379)
	FERRAMESH_CONFIG_FILE=config/config.example.yaml \
	uvicorn gateway.app:app --reload --host 0.0.0.0 --port 8080

lint:  ## Ruff lint + format check
	ruff check gateway tests
	ruff format --check gateway tests

test:  ## Run pytest with coverage
	pytest --cov=gateway --cov-report=term-missing

up:  ## docker compose up (rebuild)
	docker compose up --build -d

down:  ## docker compose down (keep volumes)
	docker compose down

logs:  ## Tail gateway logs
	docker compose logs -f gateway

bench:  ## Full benchmark sweep (1/10/50/200 concurrency, cache on + off)
	bash load_test/run_sweep.sh

bench-quick:  ## Single quick k6 run at 50 vu for 30s
	k6 run -e BASE_URL=http://localhost:8080 -e VUS=50 -e DURATION=30s load_test/k6_chat.js

clean:  ## Remove caches and build artifacts
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov build dist *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
