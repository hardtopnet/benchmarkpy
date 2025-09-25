import time
import argparse
import requests
from transformers import pipeline
import json
from datetime import datetime
import subprocess;
import platform
import os

if platform.system() == "Windows":
    user_folder = os.path.expanduser("~")
    OLLAMA_LOG_PATH = os.path.join(user_folder, "AppData", "Local", "Ollama", "server.log")
else:
    user_folder = os.path.expanduser("~")
    OLLAMA_LOG_PATH = os.path.join(user_folder, ".ollama", "server.log")

def print_banner(header, text, width=160, fill='='):
    print(f"{header} {text.center(width, fill)}")

def ts():
    return datetime.now().strftime('%H:%M:%S')

def get_ollama_layers_info(ollama_host="localhost", log_path=OLLAMA_LOG_PATH):
    # If the server is remote, we cannot access the logs
    if ollama_host not in ("localhost", "127.0.0.1"):
        return {"gpu_layers": "<remote>", "total_layers": "<remote>"}

    # Check that the log file exists
    if not os.path.exists(log_path):
        return {"gpu_layers": None, "total_layers": None}

    gpu_layers = None
    total_layers = None

    # Browse the log backwards to find the latest loading info
    with open(log_path, "r", encoding="utf-8", errors='ignore') as f:
        for line in reversed(f.readlines()):
            # Example line: "offloading 20/40 layers to GPU"
            if "offloaded" in line and "layers to GPU" in line:
                import re
                match = re.search(r"offloaded (\d+)/(\d+) layers to GPU", line)
                if match:
                    gpu_layers = int(match.group(1))
                    total_layers = int(match.group(2))
                    break

    return {"gpu_layers": gpu_layers, "total_layers": total_layers}

# Option 1: Measurement with Ollama (local API)
def benchmark_ollama(prompt, model=None, iterations=10, seeds=None):
    # Preliminary check for the presence of the model locally
    try:
        if not model:
            loaded_models = subprocess.run("ollama ps", shell=True, capture_output=True, text=True).stdout
            models_list = loaded_models.strip().split('\n')
            if models_list:
                models_list = models_list[1:]
            for idx, m in enumerate(models_list):
                tokens = m.split()
                if tokens:
                    models_list[idx] = tokens[0]
            if models_list:
                model = models_list[0]
            else:
                print(f"[Ollama] Error: no model specified and no model currently loaded in Ollama.")
                return
        else:
            tags_resp = requests.get("http://localhost:11434/api/tags")
            tags_resp.raise_for_status()
            tags = tags_resp.json().get("models", [])
            model_names = [m.get("name", "") for m in tags]
            if model not in model_names:
                print(f"[Ollama] Error: the model '{model}' is not installed locally in your Ollama instance.")
                return
    except Exception as e:
        print(f"[Ollama] Error while checking installed models: {e}")
        return
    
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True
    }
    loading_payload = {
        "model": model,
        "prompt": "",
        "stream": False
    }

    times = []
    gen_tokens_list = []
    gen_speed_list = []
    model_load_list = []
    prompt_proc_list = []
    gen_proc_list = []
    response = requests.post(url, json=loading_payload, stream=False)
    
    print("\n")
    print_banner("[Ollama]", "MODEL INFORMATION") # ============================

    print(f"[Ollama] {ts()} | Model: {model}")
    truncated_prompt = (prompt[:100] + "…") if len(prompt) > 100 else prompt
    print(f"[Ollama] {ts()} | Prompt: {truncated_prompt}")
    print(f"[Ollama] {ts()} | Iterations: {iterations}")
    print(f"[Ollama] {ts()} | Layers: {get_ollama_layers_info()['total_layers']}/{get_ollama_layers_info()['gpu_layers']} (Total/GPU)")

    print_banner("[Ollama]", "ITERATIONS") # ===================================

    for i in range(iterations):
        # Seed management per iteration
        seed = None
        if seeds and i < len(seeds):
            seed = seeds[i]
            payload["seed"] = seed
        elif "seed" in payload:
            del payload["seed"]
        start_total = time.time()
        try:
            response = requests.post(url, json=payload, stream=True)
            if response.status_code == 404:
                print(f"[Ollama] Error: the model '{model}' is not installed in your Ollama instance.")
                return
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            print(f"[Ollama] Error during Ollama request: {e}")
            return
        word_buffer = []
        last_word = ""
        full_response = ""
        last_data = None
        metrics_data = None
        print_banner("[Ollama]", "", fill='-') # ===================================
        print(f"[Ollama] {ts()} | iteration {i+1}/{iterations} | generating:", end="", flush=True)
        for line in response.iter_lines():
            if line:
                try:
                    data = json.loads(line.decode('utf-8'))
                    last_data = data
                    # If this chunk contains metrics (done: true), keep it
                    if data.get('done', False):
                        metrics_data = data
                    content = data.get('response', '')
                    if content:
                        word_buffer += content.split()
                        full_response += content
                        if len(word_buffer) > 0:
                            last_word = word_buffer[-1]
                            print(f"\r[Ollama] iteration {i+1}/{iterations} | generating: {last_word:30}", end="", flush=True)
                except Exception:
                    pass
        print("", flush=True)  # new line after generation
        elapsed_total = time.time() - start_total
        # Retrieve precise metrics if available
        data_metrics = metrics_data if metrics_data is not None else last_data
        # Use new fields from OllamaResponse
        if data_metrics and 'eval_count' in data_metrics and 'prompt_eval_count' in data_metrics:
            n_prompt_tokens = data_metrics.get('prompt_eval_count', 0)
            n_gen_tokens = data_metrics.get('eval_count', 0)
            # Durations are in nanoseconds
            model_load_ns = data_metrics.get('load_duration', None)
            prompt_proc_ns = data_metrics.get('prompt_eval_duration', None)
            gen_proc_ns = data_metrics.get('eval_duration', None)
            total_ns = data_metrics.get('total_duration', None)
            model_load_s = model_load_ns / 1e9 if model_load_ns is not None else None
            prompt_proc_s = prompt_proc_ns / 1e9 if prompt_proc_ns is not None else None
            gen_proc_s = gen_proc_ns / 1e9 if gen_proc_ns is not None else None
            total_s = total_ns / 1e9 if total_ns is not None else elapsed_total
            gen_speed = n_gen_tokens/gen_proc_s if gen_proc_s and n_gen_tokens > 0 else 0
            print(f"[Ollama] {ts()} | iteration {i+1}/{iterations} | prompt tokens: {n_prompt_tokens:4d} | generated tokens: {n_gen_tokens:4d} | speed: {gen_speed:6.2f} tok/s")
            print(f"[Ollama] {ts()} |   Model loading time: {model_load_s:.2f} s | prompt processing: {prompt_proc_s:.2f} s | generation: {gen_proc_s:.2f} s | total: {total_s:.2f}s" if None not in (model_load_s, prompt_proc_s, gen_proc_s, total_s) else f"[Ollama] {ts()} |   Model loading time: {'-' if model_load_s is None else f'{model_load_s:.2f}'} s | prompt processing: {'-' if prompt_proc_s is None else f'{prompt_proc_s:.2f}'} s | generation: {'-' if gen_proc_s is None else f'{gen_proc_s:.2f}'} s | total: {total_s:.2f}s")
            gen_tokens_list.append(n_gen_tokens)
            gen_speed_list.append(gen_speed)
            if model_load_s is not None: model_load_list.append(model_load_s)
            if prompt_proc_s is not None: prompt_proc_list.append(prompt_proc_s)
            if gen_proc_s is not None: gen_proc_list.append(gen_proc_s)
        else:
            # fallback: approximation by words
            n_gen_tokens = len(word_buffer)
            gen_speed = n_gen_tokens/elapsed_total if elapsed_total > 0 else 0
            print(f"[Ollama] {ts()} | iteration {i+1}/{iterations} | generated tokens (approx): {n_gen_tokens:4d} | approx speed: {gen_speed:7.2f} tok/s | total time: {elapsed_total:6.2f}s")
            gen_tokens_list.append(n_gen_tokens)
            gen_speed_list.append(gen_speed)
        times.append(elapsed_total)
        print_banner("[Ollama]", "", fill='-') # ===================================
    # Global summary
    print_banner("[Ollama]", "GLOBAL SUMMARY") # ===================================

    print(f"[Ollama] {ts()} | Average generated tokens: {sum(gen_tokens_list)/len(gen_tokens_list):.2f} | Average speed: {sum(gen_speed_list)/len(gen_speed_list):.2f} tok/s | Average total time: {sum(times)/len(times):.2f}s")
    if model_load_list:
        print(f"[Ollama] {ts()} | Average model loading: {sum(model_load_list)/len(model_load_list):.2f}s")
    if prompt_proc_list:
        print(f"[Ollama] {ts()} | Average prompt processing: {sum(prompt_proc_list)/len(prompt_proc_list):.2f}s")
    if gen_proc_list:
        print(f"[Ollama] {ts()} | Average generation: {sum(gen_proc_list)/len(gen_proc_list):.2f}s")
    print_banner("[Ollama]", "") # ===================================
    avg_time = sum(times) / len(times)
    print(f"Ollama - {iterations} inferences: {iterations/ sum(times):.2f} inferences/sec (average: {avg_time:.2f}s)")

# Option 2: Measurement by loading a local LLM (ex: transformers)
def benchmark_local_llm(prompt, model_name="distilbert-base-uncased", iterations=10):
    try:
        pipe = pipeline("text-generation", model=model_name)
    except Exception as e:
        print(f"[Local] {ts()} | Error while loading HF model: {e}")
        return
    
    times = []
    gen_tokens_list = []
    gen_speed_list = []
    window = 3  # smoothing window size
    for i in range(iterations):
        start = time.time()
        result = pipe(prompt, max_new_tokens=10)
        elapsed = time.time() - start
        # Estimate the number of generated tokens (approximation)
        gen_text = result[0]['generated_text'] if isinstance(result, list) and 'generated_text' in result[0] else str(result)
        n_gen_tokens = len(gen_text.split())
        gen_speed = n_gen_tokens/elapsed if elapsed > 0 else 0
        print(f"[Local] {ts()} | iteration {i+1}/{iterations} | generated tokens (approx): {n_gen_tokens:4d} | approx speed: {gen_speed:7.2f} tok/s | time: {elapsed:6.2f}s", flush=True)
        gen_tokens_list.append(n_gen_tokens)
        gen_speed_list.append(gen_speed)
        times.append(elapsed)
        lissage = times[-window:] if len(times) >= window else times
        avg_lisse = sum(lissage) / len(lissage)
        inf_rate = 1 / avg_lisse if avg_lisse > 0 else 0
        print(f"[Local] {ts()} | iteration {i+1}/{iterations} | smoothed rate ({len(lissage)} last): {inf_rate:.2f} inf/s", flush=True)
        print("[Local] " + "-"*80)
    # Global summary
    print("\n")
    print_banner("[Local]", "GLOBAL SUMMARY") # ===================================

    print(f"[Local] {ts()} | Average generated tokens: {sum(gen_tokens_list)/len(gen_tokens_list):.2f} | Average speed: {sum(gen_speed_list)/len(gen_speed_list):.2f} tok/s | Average total time: {sum(times)/len(times):.2f}s")

    print_banner("[Local]", "") # ===================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Benchmark LLM inference rate (Ollama or local).\n"
                    "- Limit to 10 iterations max.\n"
                    "- Option --seeds to provide a list of seeds (as many as iterations).\n"
                    "- Use --seeds random or --seeds r to generate random seeds.\n"
                    "- By default, a table of 10 predefined seeds is used (truncated according to the number of iterations)."
    )
    parser.add_argument("--mode", choices=["ollama", "local"], required=True, help="Benchmark mode: ollama or local")
    parser.add_argument("--prompt", type=str, default="give me a brief description of chaos theory.", help="Prompt to use")
    parser.add_argument("--iterations", type=int, default=10, help="Number of iterations (max 10)")
    parser.add_argument("--model", type=str, default=None, help="Model name (Ollama or transformers)")
    parser.add_argument("--seeds", type=str, default=None, help="List of seeds separated by commas (ex: 42,123,999)")
    args = parser.parse_args()

    hardcoded_seeds = [42, 123, 999, 2024, 31415, 27182, 7, 888, 1111, 4242]
    max_iterations = 10

    if args.iterations > max_iterations:
        print(f"[Error] The requested number of iterations ({args.iterations}) exceeds the maximum allowed ({max_iterations}).")
        exit(1)

    import random
    seeds = None
    if args.seeds:
        if args.seeds.strip().lower() in ["random", "r"]:
            seeds = [random.randint(0, 2**31-1) for _ in range(args.iterations)]
        else:
            seeds = [int(s) for s in args.seeds.split(",") if s.strip().isdigit()]
            if len(seeds) != args.iterations:
                print(f"[Error] The number of seeds provided ({len(seeds)}) does not match the requested number of iterations ({args.iterations}).")
                exit(1)
    else:
        seeds = hardcoded_seeds[:args.iterations]

    if args.mode == "ollama":
        model = args.model or None
        benchmark_ollama(args.prompt, model, args.iterations, seeds)
    else:
        model = args.model or "distilbert-base-uncased"
        benchmark_local_llm(args.prompt, model, args.iterations)