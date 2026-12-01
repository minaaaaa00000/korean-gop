@echo off
setlocal
cd /d "%~dp0"
echo === Korean pronunciation MVP setup ===
where py >nul 2>nul
if errorlevel 1 (
  echo Python launcher not found. Install Python 3.12 from python.org and check "Add Python to PATH".
  pause
  exit /b 1
)
py -3.12 --version
if errorlevel 1 (
  echo Python 3.12 is required. Install it from https://www.python.org/downloads/release/python-312/
  pause
  exit /b 1
)
if not exist .venv py -3.12 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements-windows.txt
python -m nltk.downloader -d nltk_data cmudict
if not exist model\onnx mkdir model\onnx
if not exist model\onnx\model_quantized.onnx (
  echo Downloading pronunciation model (large file, please wait)...
  curl -L --fail https://huggingface.co/chegrowk/ko-phone-int8/resolve/main/onnx/model_quantized.onnx -o model\onnx\model_quantized.onnx
  if errorlevel 1 (
    echo Model download failed. Please run this installer again.
    pause
    exit /b 1
  )
)
echo.
echo Setup complete. Double-click run_windows.bat to start the website.
pause
