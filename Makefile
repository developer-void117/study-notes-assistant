# Uses uv (https://docs.astral.sh/uv/). Works on Linux/macOS and on Windows with Git Bash + make.
# Without make on Windows, run the commands after each target by hand.
ifeq ($(OS),Windows_NT)
  BIN := .venv/Scripts
else
  BIN := .venv/bin
endif
PY := $(BIN)/python

.PHONY: venv lock install lint format test audit precommit clean

venv:
	uv venv --python 3.11 .venv

lock:  ## Re-pin dependencies after editing requirements*.in
	uv pip compile requirements.in -o requirements.txt --python-version 3.11
	uv pip compile requirements-dev.in -o requirements-dev.txt --python-version 3.11

install: venv
	uv pip sync --python $(PY) requirements.txt requirements-dev.txt
	$(BIN)/pre-commit install

lint:
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format:
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

test:
	$(PY) -m pytest

audit:
	$(BIN)/pip-audit -r requirements.txt
	$(BIN)/bandit -c pyproject.toml -r app scripts ui

precommit:
	$(BIN)/pre-commit run --all-files

clean:
	rm -rf .pytest_cache .ruff_cache
