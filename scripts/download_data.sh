#!/usr/bin/env bash
set -euo pipefail
uv run python -m mmpcbench.download_data "$@"
