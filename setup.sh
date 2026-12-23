#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if ! command -v python3 &> /dev/null; then
    echo "[ERROR] python3 is not installed or not in PATH."
    exit 1
fi
python3 bootstrap.py
