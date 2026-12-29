"""Compare prompted JSON with schema-constrained generation.

Run:
    python -m ai_engineering_lab.prompt_engineering.structured_output

Install the optional dependencies first:
    python -m pip install -e ".[prompt-engineering]"
"""

import argparse
import json
import sys
from typing import Literal

import torch
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL_ID = "Qwen/Qwen3-0.6B"

TICKET = (
    "Since installing the latest version, the Android app closes whenever "
    "I open my recent transactions. I have reinstalled it, but that did not "
    "help. I need to check a payment today and this is becoming frustrating."
)


class SupportTicket(BaseModel):
    """The structure expected by a downstream support workflow."""

    category: Literal["billing", "technical", "account", "other"]
    priority: Literal["low", "normal", "high"]
    sentiment: Literal["positive", "neutral", "negative"]
    summary: str = Field(min_length=10, max_length=180)


def build_chat_prompt(tokenizer: object, ticket: str) -> str:
    """Render the same chat prompt for both generation approaches."""
    messages = [
        {
            "role": "system",
            "content": (
                "You classify customer support messages. Do not invent facts."
            ),
        },
        {
            "role": "user",
            "content": (
                "Classify this support ticket. Return a JSON object with "
                "category (billing, technical, account or other), priority "
                "(low, normal or high), sentiment (positive, neutral or "
                "negative), and a concise summary.\n\n"
                f"Ticket:\n{ticket}"
            ),
        },
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def generate_unconstrained(
    model: object,
    tokenizer: object,
    prompt: str,
    device: str,
) -> str:
    """Ask for JSON using instructions only; the model can still ignore them."""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=180,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output_ids[0, inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare prompted JSON with constrained JSON generation."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Device: {device}")
    print(f"Model: {args.model}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
    ).to(device)
    model.eval()
    prompt = build_chat_prompt(tokenizer, TICKET)

    print("\n=== 1. Prompted JSON (unconstrained) ===")
    raw_output = generate_unconstrained(model, tokenizer, prompt, device)
    print(raw_output)
    try:
        parsed = SupportTicket.model_validate_json(raw_output)
        print("\nPydantic validation: passed")
        print(json.dumps(parsed.model_dump(), indent=2))
    except Exception as error:
        print(f"\nPydantic validation: failed ({error})")

    print("\n=== 2. Schema-constrained JSON (Outlines) ===")
    from outlines import Generator, from_transformers

    outlines_model = from_transformers(model, tokenizer)
    generator = Generator(outlines_model, SupportTicket)
    constrained_output = generator(prompt)
    parsed = (
        constrained_output
        if isinstance(constrained_output, SupportTicket)
        else SupportTicket.model_validate_json(str(constrained_output))
    )
    print(json.dumps(parsed.model_dump(), indent=2))
    print("\nPydantic validation: passed")


if __name__ == "__main__":
    main()
