#!/bin/bash
set -e
cd "$(dirname "$0")"
echo "=== Korean pronunciation MVP setup for macOS ==="
if ! command -v python3.12 >/dev/null 2>&1; then
  echo "Python 3.12 is required."
  echo "Download and install it from https://www.python.org/downloads/release/python-312/"
  echo "Then rerun this script."
  exit 1
fi
if [ ! -d .venv ]; then
  python3.12 -m venv .venv
fi
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-mac.txt
python -m nltk.downloader -d ./nltk_data cmudict
mkdir -p model/onnx
if [ ! -f model/onnx/model_quantized.onnx ]; then
  echo "Downloading the pronunciation model (large file)..."
  curl -L --fail https://huggingface.co/chegrowk/ko-phone-int8/resolve/main/onnx/model_quantized.onnx -o model/onnx/model_quantized.onnx
fi
echo ""
echo "Setup finished! Start the app by running ./run_mac.sh"
