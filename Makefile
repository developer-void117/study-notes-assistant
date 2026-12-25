# Uses uv (https://docs.astral.sh/uv/). Works on Linux/macOS and on Windows with Git Bash + make.
# Without make on Windows, run the commands after each target by hand.
ifeq ($(OS),Windows_NT)
  BIN := .venv/Scripts
else
  BIN := .venv/bin
endif
PY := $(BIN)/python
# One cross-platform lock, CPU-only torch, sha256 hashes for every package.
LOCK_FLAGS := --universal --torch-backend cpu --python-version 3.11 --generate-hashes

.PHONY: venv lock install lint format test audit precommit clean api ui samples eval

venv:
	uv venv --python 3.11 .venv

lock:  ## Re-pin dependencies after editing requirements*.in
	uv pip compile requirements.in -o requirements.txt $(LOCK_FLAGS)
	uv pip compile requirements-dev.in -o requirements-dev.txt $(LOCK_FLAGS)

install: venv
	uv pip sync --torch-backend cpu --python $(PY) requirements.txt requirements-dev.txt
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
	PIP_AUDIT=$(BIN)/pip-audit sh scripts/audit_deps.sh
	$(BIN)/bandit -c pyproject.toml -r app scripts ui

precommit:
	$(BIN)/pre-commit run --all-files

api:  ## FastAPI on :8000 (ENABLE_API_DOCS=true for /docs)
	$(PY) -m uvicorn app.api.main:create_app --factory --host 127.0.0.1 --port 8000

ui:   ## Streamlit on :8501
	$(BIN)/streamlit run ui/streamlit_app.py

samples:
	$(PY) scripts/make_sample_pdf.py

eval:
	$(PY) eval/run_eval.py

clean:
	rm -rf .pytest_cache .ruff_cache
