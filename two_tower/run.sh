#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="python3"
fi

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/recommender.py" \
  --ratings-csv "${ROOT_DIR}/ml-latest-small/ratings.csv" \
  --movies-csv "${ROOT_DIR}/ml-latest-small/movies.csv" \
  --tags-csv "${ROOT_DIR}/ml-latest-small/tags.csv" \
  "$@"
