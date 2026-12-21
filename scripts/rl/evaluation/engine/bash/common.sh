#!/usr/bin/env bash

# PROJECT_ROOT identifies the FieldForge checkout whose loader and outputs are used.
COMMON_ROOT="${FIELDFORGE_EVAL_COMMON_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PROJECT_ROOT="${PROJECT_ROOT:-${ROOT:-}}"
if [[ -z "$PROJECT_ROOT" ]]; then
  echo "[error] set PROJECT_ROOT to a FieldForge checkout" >&2
  return 2 2>/dev/null || exit 2
fi
PROJECT_ROOT="$(cd "$PROJECT_ROOT" && pwd)"
ROOT="$PROJECT_ROOT"
export COMMON_ROOT PROJECT_ROOT ROOT

if [[ -z "${PYTHON_BIN:-}" ]]; then
  python_candidates=(
    "$PROJECT_ROOT/.venv/bin/python"
  )
  for candidate in "${python_candidates[@]}"; do
    if [[ -x "$candidate" ]]; then
      PYTHON_BIN="$candidate"
      break
    fi
  done
  if [[ -z "${PYTHON_BIN:-}" ]]; then
    PYTHON_BIN="$(command -v python3 || true)"
  fi
fi
export PYTHON_BIN
