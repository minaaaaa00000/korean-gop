# macOS setup for team testers

1. Download this repository as ZIP and unzip it.
2. Install Python 3.12 from https://www.python.org/downloads/release/python-312/
3. Open Terminal, type `cd `, add a space, then drag the extracted project folder into Terminal and press Enter.
4. Run: `bash install_mac.sh`
   - This installs packages, downloads NLTK data and the ONNX pronunciation model.
   - The model download is large; wait for the script to finish.
5. Start the app: `bash run_mac.sh`
6. Open http://127.0.0.1:5000 in Chrome.
7. Allow microphone access when asked.

To stop the server, return to Terminal and press Control+C.

The app runs on the tester's Mac locally. No cloud server or paid hosting is needed.
