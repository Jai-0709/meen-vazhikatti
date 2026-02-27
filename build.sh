#!/usr/bin/env bash
# build.sh — Render build script
set -o errexit

pip install -r requirements.txt

echo "Preparing training data..."
python ml/prepare_data.py

echo "Training ML model..."
python ml/train_model.py

echo "Build complete!"
