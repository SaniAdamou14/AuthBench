.PHONY: install install-lanl install-all lint typecheck test demo report preflight clean

VENV := .venv
# uv through the Windows launcher where `uv` is often not on PATH, uv itself elsewhere.
ifeq ($(OS),Windows_NT)
UV ?= py -3.11 -m uv
else
UV ?= uv
endif
PY := $(UV) run --python $(VENV)

# `--locked`: fail if uv.lock and pyproject.toml disagree, so reports/demo/ stays reproducible.

# What CI installs (demo and tests, CPU-only torch); `dvc repro` also needs install-lanl.
install:
	$(UV) sync --extra classical --extra deep --extra graph --extra dev --locked --python 3.11

# Real-dataset run: the autoencoders, DVC and MLflow.
install-lanl:
	$(UV) sync --extra classical --extra deep --extra tracking --extra dev --locked --python 3.11

install-all:
	$(UV) sync --extra all --locked --python 3.11

lint:
	$(PY) ruff check src tests scripts
	$(PY) ruff format --check src tests scripts

typecheck:
	$(PY) mypy src

test:
	$(PY) pytest

demo:
	$(PY) authbench demo

# Disk, memory and dependency check for a full LANL run; non-zero exit if this machine cannot hold it.
preflight:
	$(PY) authbench preflight

report: demo
	@echo "Tables and figures written under reports/ (see reports/tables, reports/figures)."

clean:
	rm -rf outputs multirun .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
