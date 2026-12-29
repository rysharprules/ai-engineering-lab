"""Compare Q4 and Q8 GGUF quantisations of the same Qwen3 model."""

import argparse
import gc
import os
import time

from huggingface_hub import hf_hub_download
from llama_cpp import Llama

REPO_ID = "ggml-org/Qwen3-0.6B-GGUF"
PROMPT = "Explain quantisation in a language model in two short sentences."
QUANTIZATIONS = {
    "q4": "Qwen3-0.6B-Q4_0.gguf",
    "q8": "Qwen3-0.6B-Q8_0.gguf",
}


def run_quantization(label: str, filename: str, gpu_layers: int, context_size: int) -> None:
    print(f"\n=== {label.upper()} quantisation ({filename}) ===")
    model_path = hf_hub_download(repo_id=REPO_ID, filename=filename)
    file_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    print(f"Model file size: {file_size_mb:.1f} MiB")

    started = time.perf_counter()
    model = Llama(
        model_path=model_path,
        n_ctx=context_size,
        n_gpu_layers=gpu_layers,
        verbose=False,
    )
    print(f"Load time: {time.perf_counter() - started:.1f}s")
    started = time.perf_counter()
    response = model.create_chat_completion(
        messages=[
            {"role": "system", "content": "You are a concise technical tutor."},
            {"role": "user", "content": PROMPT},
        ],
        temperature=0.2,
        max_tokens=100,
    )
    print(response["choices"][0]["message"]["content"])
    print(f"Generation time: {time.perf_counter() - started:.1f}s")
    del model
    gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two GGUF quantisation levels.")
    parser.add_argument("--quantization", choices=("q4", "q8", "both"), default="both")
    parser.add_argument(
        "--gpu-layers",
        type=int,
        default=0,
        help="Layers to offload to a supported GPU build (default: 0 / CPU).",
    )
    parser.add_argument("--context-size", type=int, default=2048)
    args = parser.parse_args()
    selected = ("q4", "q8") if args.quantization == "both" else (args.quantization,)
    for quantization in selected:
        run_quantization(quantization, QUANTIZATIONS[quantization], args.gpu_layers, args.context_size)


if __name__ == "__main__":
    main()
