#!/usr/bin/env bash
set -e                      # stop if any step fails
cd "$(dirname "$0")"        # run from the script's folder

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python nn.py