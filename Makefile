.PHONY: install fmt lint typecheck test check run experiments clean

install:
	uv sync
	uv run pre-commit install

fmt:
	uv run ruff format .
	uv run ruff check --fix .

lint:
	uv run ruff format --check .
	uv run ruff check .

typecheck:
	uv run ty check

test:
	uv run pytest --cov

check: lint typecheck test

# Demo: mine data/mushrooms.txt at 50% support. Override, e.g.: make run INPUT=data/chess.txt PERCENT=90
INPUT ?= data/mushrooms.txt
PERCENT ?= 50

run:
	uv run python -m fpgrowth_project.main $(INPUT) -p $(PERCENT)

# All experiments (E1-E3, 3 repeats, 10 min limit) into results/. Narrow down, e.g.: make experiments EXPERIMENTS_ARGS="-e E1 -d mushrooms"
EXPERIMENTS_ARGS ?=

experiments:
	uv run python -m fpgrowth_project.experiments $(EXPERIMENTS_ARGS)

clean:
	find . -type d \( -name __pycache__ -o -name .pytest_cache -o -name .ruff_cache -o -name .mypy_cache \) -not -path "./.venv/*" -prune -exec rm -rf {} +
	rm -rf .coverage coverage.xml htmlcov dist build *.egg-info
