# Benchmarkpy

Benchmarkpy is a Python command-line utility to perform a basic benchmark on LLMs.
This mostly measures the output speed of inference (in tokens/second).
This tool supports Ollama models and transformers models.

## Features

- very lightweight
- supports Ollama GGUF models
- supports transformers .safetensors models (HuggingFace)
- dynamic output display

## Installation

1. Clone the repository
  ```bash
  git clone https://github.com/hardtopnet/benchmarkpy.git
  ```
2. (optional) Install pytorch with the `install_pytorch.py` script.
Make sure to adjust the script to match the [required CUDA version depending on your GPU](https://en.wikipedia.org/wiki/CUDA#GPUs_supported).
2. (optional) Install pytorch manually from the [official pytorch page](https://pytorch.org/get-started/locally/)
3. Install dependencies
  ```bash
  pip install -r requirements.txt
  ```

## Usage

```bash
usage: benchmark.py [-h] --mode {ollama,local} [--prompt PROMPT] [--iterations ITERATIONS] [--model MODEL] [--seeds SEEDS]
```


