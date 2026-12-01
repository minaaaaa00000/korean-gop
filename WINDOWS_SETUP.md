# Windows team testing setup

1. Download the repository ZIP from GitHub and extract it.
2. Install Python 3.12 (64-bit) from https://www.python.org/downloads/release/python-312/ and select "Add Python to PATH".
3. Double-click `install_windows.bat`. It installs dependencies, downloads NLTK data and the ONNX model.
4. After setup finishes, double-click `run_windows.bat`.
5. Open http://127.0.0.1:5000 in a browser.
6. Allow microphone access when prompted. Use Chrome or Edge.

The first setup requires an internet connection and downloads a large ONNX model. The app runs locally on that computer. Do not close the console while testing.

If Windows SmartScreen prompts, verify the files were downloaded from this repository before choosing to run them.
