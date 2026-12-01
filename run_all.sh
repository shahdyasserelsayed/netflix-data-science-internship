#!/bin/bash
# Runs the full pipeline from the project root:  bash run_all.sh
set -e
pip install -r requirements.txt
python run_all.py
