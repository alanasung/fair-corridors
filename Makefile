PYTHON ?= python3.12
VENV := .venv
BIN := $(VENV)/bin
STAMP := $(VENV)/.installed

export MPLCONFIGDIR := $(CURDIR)/.cache/matplotlib

.PHONY: setup test smoke reproduce clean

setup: $(STAMP)

$(STAMP): requirements.txt
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --no-cache-dir --quiet --upgrade pip
	$(BIN)/pip install --no-cache-dir --quiet -r requirements.txt
	touch $(STAMP)

test: $(STAMP)
	$(BIN)/python -m pytest -q tests

smoke: $(STAMP)
	$(BIN)/python -m fair_corridors.experiment --profile smoke

reproduce: $(STAMP)
	$(BIN)/python -m fair_corridors.experiment --profile full

clean:
	rm -rf $(VENV) .cache .pytest_cache results/smoke
