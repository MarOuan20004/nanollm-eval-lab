.PHONY: install install-gpu test test-all lint format bench-kv train generate demo ablation eval-mock eval-external eval-live docker-build docker-test clean

VENV_BIN ?= $(shell if [ -d .venv/bin ]; then echo .venv/bin/; fi)
PYTHON ?= $(VENV_BIN)python3
PYTEST ?= $(VENV_BIN)pytest
RUFF ?= $(VENV_BIN)ruff
MYPY ?= $(VENV_BIN)mypy
PROMPT ?= Once upon a time, a little
MAX_NEW_TOKENS ?= 80

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"

install-gpu:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev,gpu]"

test:
	$(PYTEST) -m "not slow and not gpu" --cov=src/nanollm --cov-report=term-missing -v

test-all:
	$(PYTEST) tests/ -v

lint:
	$(RUFF) check src/ scripts/ tests/
	$(RUFF) format --check src/ scripts/ tests/
	$(MYPY) src/

format:
	$(RUFF) format src/ scripts/ tests/
	$(RUFF) check --fix src/ scripts/ tests/

bench-kv:
	$(PYTHON) scripts/benchmark_kv_cache.py --lengths 64 128 256 512 1024

train:
	$(PYTHON) scripts/train_nano.py --steps 600

generate:
	$(PYTHON) scripts/generate.py --prompt "$(PROMPT)" --max-new-tokens $(MAX_NEW_TOKENS)

demo:
	$(PYTHON) scripts/demo_app.py --port 8050

ablation:
	$(PYTHON) scripts/run_ablation.py --steps 250

eval-mock:
	$(PYTHON) scripts/evaluate_factuality.py --client-mode mock --test-set benchmarks/factuality_test_set_50.json --output-prefix factuality_eval

eval-external:
	$(PYTHON) scripts/evaluate_factuality.py --client-mode mock --test-set benchmarks/factuality_external_25.json --output-prefix factuality_external

eval-live:
	bash scripts/run_live_eval.sh

docker-build:
	docker build -t nanollm-eval-lab:cpu .

docker-test:
	docker run --rm nanollm-eval-lab:cpu

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage
