.PHONY: install test lint format typecheck ci clean

# Install project in editable mode with dev extras
install:
	pip install -e ".[dev]"

# Run tests excluding slow/LLM-dependent suites
test:
	pytest -m "not llm and not benchmark"

# Run full test suite (slow)
test-all:
	pytest

# Lint with ruff
lint:
	ruff check src tests evals

# Auto-fix lint issues and format
format:
	ruff check --fix src tests evals
	ruff format src tests evals

# Type check with mypy
typecheck:
	mypy src

# Full CI gate: lint + typecheck + test
ci: lint typecheck test

# Remove build artifacts and caches
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .mypy_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .ruff_cache -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -rf dist/ build/ *.egg-info/

# Set up pre-commit hooks
hooks:
	pre-commit install

# Run pre-commit on all files
pre-commit:
	pre-commit run --all-files
