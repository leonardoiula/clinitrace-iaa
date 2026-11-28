.PHONY: install generate audit test lint eval-dev eval-test ui clean

PYTHON ?= .venv/Scripts/python.exe
PYTEST ?= .venv/Scripts/pytest.exe
RUFF ?= .venv/Scripts/ruff.exe

install:
	python -m venv .venv
	$(PYTHON) -m pip install -e ".[dev]"

generate:
	$(PYTHON) -m clinitrace generate-dataset --seed 42

audit:
	$(PYTHON) -m clinitrace audit-dataset

test:
	$(PYTEST) -q

lint:
	$(RUFF) check src tests

eval-dev:
	$(PYTHON) -m clinitrace eval --split dev --mode baseline

eval-test:
	$(PYTHON) -m clinitrace eval --split test --mode agent

ui:
	$(PYTHON) -m streamlit run src/clinitrace/ui/app.py

clean:
	rm -rf .pytest_cache .ruff_cache build dist
