# Contributing to NanoLLM-Eval-Lab

Thank you for your interest in contributing. Please follow the setup and quality checks below before opening a pull request.

## Development Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

For CUDA 4-bit NF4 QLoRA experiments (`bitsandbytes`):

```bash
pip install -e ".[dev,gpu]"
```

## Code Quality Checks

All pull requests must pass Ruff linting/formatting, Mypy type checking, and the fast unit/NLI test suite:

```bash
ruff check src/ scripts/ tests/
ruff format --check src/ scripts/ tests/
mypy src/
pytest -m "not slow and not gpu" -v
```

## Pytest Markers

- Default CI (`-m "not slow and not gpu"`): fast unit tests, KV-cache numerical parity (`< 1e-5`), ablation variant checks, citation/abstention logic, NLI discrimination, and LoRA CPU dry-run.
- `@pytest.mark.slow`: CPU training convergence tests (`test_single_batch_overfit_cpu_under_30_seconds`), executed in weekly scheduled CI.
- `@pytest.mark.gpu`: CUDA + `bitsandbytes` 4-bit tests.

## Commit Conventions

Use [Conventional Commits](https://www.conventionalcommits.org/): `feat(...)`, `fix(...)`, `docs(...)`, `test(...)`, `perf(...)`, `chore(...)`.
