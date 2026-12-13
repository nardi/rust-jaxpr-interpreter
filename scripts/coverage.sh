#!/usr/bin/env bash
# Measure the line coverage of the Rust crate and of the Python package, and fail if a
# line is not executed by a test.
#
# The Rust coverage combines the Rust unit tests and the Python tests. The Python tests
# run with an instrumented build of the extension, so that they count for the parsing
# code that only a real Jaxpr executes.
set -euo pipefail
cd "$(dirname "$0")/.."

source <(cargo llvm-cov show-env --sh)
cargo llvm-cov clean --workspace
# The Rust unit tests embed the interpreter that `.venv` is based on. `PYTHONPATH` makes
# the NumPy package in `.venv` importable in that interpreter.
export PYO3_PYTHON="$PWD/.venv/bin/python"
PYTHONPATH="$(uv run --no-sync python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" \
    cargo test
uv run --no-sync maturin develop --uv
uv run --no-sync coverage run --source=oxijax -m pytest -q -p no:cacheprovider
uv run --no-sync coverage report --show-missing --fail-under=100
cargo llvm-cov report --fail-uncovered-lines 0 --show-missing-lines
