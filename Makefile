# ── Waste Sorter — Makefile ───────────────────────────────────────────────────
# Works on Linux / macOS / Git-Bash on Windows.  For cmd.exe, run the
# commands directly (e.g. `pip install -r requirements.txt`).
# ─────────────────────────────────────────────────────────────────────────────

PYTHON  ?= python
PIP     ?= pip
MODEL   ?=
CONFIG  ?= configs/config.yaml
PY=3.12.3
PROJECT_NAME=smartbin-project


.PHONY: help install train evaluate run clean lint

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

# ── Setup ─────────────────────────────────────────────────────────────────────

clean:  ## Remove caches, logs, and compiled files
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	rm -rf logs/*.csv logs/*.json logs/snapshots logs/tb_* .pytest_cache
	rm -f pyproject.toml
	rm -f .python-version
	rm -f uv.lock

init: clean
	uv init --name $(PROJECT_NAME) -p python$(PY) --vcs none --bare 
	uv python pin $(PY)
	# Use Python with regex to modify the file
	python -c "import re; f=open('pyproject.toml', 'r'); content=f.read(); f.close(); content=re.sub(r'requires-python = \">=.*\"', 'requires-python = \"==$(PY)\"', content); f=open('pyproject.toml', 'w'); f.write(content); f.close()"
	uv lock

setup: init


install:  ## Install all dependencies
	uv add -r requirements.txt


install+: setup install


# ── Training & Evaluation ────────────────────────────────────────────────────

train:  ## Train a model  (MODEL=vgg16|yolo|mobilenet)
	uv run python -m scripts.train $(if $(MODEL),--model $(MODEL)) --config $(CONFIG)

evaluate:  ## Evaluate a trained model
	uv run python -m scripts.evaluate $(if $(MODEL),--model $(MODEL)) --config $(CONFIG)

# ── Real-time Demo ────────────────────────────────────────────────────────────

run:  ## Start the OpenCV real-time detection CLI
	uv run python -m app.cli $(if $(MODEL),--model $(MODEL)) --config $(CONFIG)

# ── Housekeeping ──────────────────────────────────────────────────────────────


lint:  ## Lint with ruff (install: pip install ruff)
	uv run python -m ruff check .
