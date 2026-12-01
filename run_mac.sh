#!/bin/bash
set -e
cd "$(dirname "$0")"
if [ ! -f .venv/bin/activate ]; then
  echo "Run ./install_mac.sh first."
  exit 1
fi
source .venv/bin/activate
export NLTK_DATA="$(pwd)/nltk_data"
python app.py
