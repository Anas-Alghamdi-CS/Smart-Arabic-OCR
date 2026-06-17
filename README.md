# LLM Project

## Description
This is an AI-backend Flask application that acts as an Enhanced Arabic Text Correction tool. It leverages large language models (LLMs) via `llama_cpp_python` and Vision-Language models like Qwen2.5-VL using `transformers`.

## Prerequisites
- Python 3.9+
- A compatible GPU (optional but highly recommended for fast inference).
- The models downloaded and placed in the appropriate local cache directory (e.g., `E:\Models\cache` as configured in `app.py`).

## Installation
1. Open your terminal in the project directory.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *Note: You may need to install `llama-cpp-python` with specific hardware acceleration flags depending on your system (e.g., CUDA).*

## How to Run
1. Run the Flask application:
   ```bash
   python app.py
   ```
2. The server will start locally. Open your browser and go to the local server address (usually `http://127.0.0.1:5000/`).
