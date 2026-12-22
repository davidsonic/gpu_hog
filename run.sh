#!/bin/bash
# Syncs the uv env (first run only; cached afterwards) and launches the hog.
set -e
cd "$(dirname "$0")"
uv sync
exec uv run python gpu_hog.py
