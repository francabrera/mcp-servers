#!/usr/bin/env bash
# Run the full local check suite (mirrors upstream CI).
set -euo pipefail

echo "==> ruff check"
uv run ruff check src tests
echo "==> ruff format --check"
uv run ruff format --check src tests
echo "==> mypy"
uv run mypy --config-file mypy.ini src
echo "==> bandit"
uv run bandit -c pyproject.toml -r src
echo "==> pytest"
uv run pytest tests/ -v --cov=src --cov-report=term-missing

echo "==> license headers"
missing=0
while IFS= read -r f; do
  head -1 "$f" | grep -q '^# This code is part of Qiskit\.$' || { echo "MISSING HEADER: $f"; missing=1; }
done < <(find src tests -name '*.py')
[ "$missing" -eq 0 ] || { echo "license header check FAILED"; exit 1; }

echo "All checks passed."
