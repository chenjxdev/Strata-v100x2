#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$repo_root"
exec "${PYTHON:-python3}" -m serve.server --engine strata \
    --config docs/qwen4-35b-a3b-v100-x2.json --port 8080
