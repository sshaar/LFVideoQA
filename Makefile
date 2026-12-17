# Shortcuts. Each target is a thin wrapper over `lfvqa <stage>`; see MANUAL.md.
#   FILM=sinners-2025   one film instead of the whole corpus
#   ARGS="--force"      extra flags passed through to the stage
#   PY=python           interpreter

PY      ?= python
LFVQA    = $(PY) -m lfvqa.cli
FILM    ?=
ARGS    ?=
FILM_ARG = $(if $(FILM),--film $(FILM),)

.DEFAULT_GOAL := help
.PHONY: help install check test clean align segments caption filmqa zeroshot

help:  ## Show this list
	@grep -hE '^[a-z][a-zA-Z0-9_-]*:.*?## ' $(MAKEFILE_LIST) \
	  | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-12s %s\n", $$1, $$2}'

install:  ## Editable install with the test extras
	$(PY) -m pip install -e ".[parsing,dev]"

check:  ## Import every module and run every CLI's --help
	$(PY) scripts/check_repo.py

test:  ## Run the test suite (no network or GPU)
	$(PY) -m pytest -q

clean:  ## Remove caches and build metadata
	find . -name __pycache__ -type d -not -path './.git/*' -exec rm -rf {} + 2>/dev/null || true
	rm -rf build dist *.egg-info src/*.egg-info

align:  ## Match subtitles to screenplays; build the per-film index
	$(LFVQA) align.build $(if $(FILM),$(FILM_ARG),--all) $(ARGS)

segments:  ## Slurm: cut films into 10 s segments and extract their clips
	sbatch slurm/baselines/segments.sbatch $(FILM_ARG) $(ARGS)

caption:  ## Slurm: caption every segment with a VLM
	sbatch slurm/baselines/caption.sbatch $(FILM_ARG) $(ARGS)

filmqa:  ## Slurm: the whole-film video baseline
	sbatch slurm/baselines/filmqa.sbatch $(FILM_ARG) $(ARGS)

zeroshot:  ## The agent at one tier: make zeroshot ARGS="--gran fast"
	$(LFVQA) zeroshot $(ARGS)
