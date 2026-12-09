PYTHON ?= python3.12
VENV := .venv
BIN := $(VENV)/bin
STAMP := $(VENV)/.installed

export MPLCONFIGDIR := $(CURDIR)/.cache/matplotlib

.PHONY: setup test smoke dev reproduce figures budget-check diagnostics repro-check clean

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

# Candidate settings on development seeds; writes results/dev/ and the README selection table.
dev: $(STAMP)
	$(BIN)/python -m fair_corridors.experiment --profile dev

# The reported run, on seeds never used for a choice.
reproduce: $(STAMP)
	$(BIN)/python -m fair_corridors.experiment --profile full

# Figures need matplotlib; RESULTS defaults to the committed full run.
RESULTS ?= results/results.json
figures: $(STAMP)
	$(BIN)/python -m fair_corridors.plots $(RESULTS)

budget-check: $(STAMP)
	$(BIN)/python -m fair_corridors.budget_check

diagnostics: $(STAMP)
	$(BIN)/python -m fair_corridors.diagnostics

# Two smoke runs with different worker counts must produce identical results.
repro-check: $(STAMP)
	$(BIN)/python -m fair_corridors.experiment --profile smoke --workers 1 --out results/smoke/repeat_a
	$(BIN)/python -m fair_corridors.experiment --profile smoke --workers 2 --out results/smoke/repeat_b
	$(BIN)/python -m fair_corridors.reproducibility results/smoke/repeat_a/results.json results/smoke/repeat_b/results.json

clean:
	rm -rf $(VENV) .cache .pytest_cache results/smoke
