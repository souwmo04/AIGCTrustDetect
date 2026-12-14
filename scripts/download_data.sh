#!/usr/bin/env bash
# Download the official Task 1 training data (175 MiB) into data/.
set -euo pipefail
mkdir -p data
curl -L -o data/train.json \
  https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-training-v1/train.json
python src/data.py
