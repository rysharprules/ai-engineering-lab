"""Compare prompt-engineering techniques with a local Qwen3 model.

Run:
    python -m ai_engineering_lab.prompt_engineering.prompt_experiments
    python -m ai_engineering_lab.prompt_engineering.prompt_experiments --exercise few-shot
    python -m ai_engineering_lab.prompt_engineering.prompt_experiments --exercise all --model Qwen/Qwen3-1.7B

The first run downloads the selected model from Hugging Face.
"""

import argparse
import sys
from typing import Any

DEFAULT_MODEL_ID = "Qwen/Qwen3-0.6B"

SAMPLE_TEXT = (
    "The mobile app crashes whenever I try to open my recent transactions. "
    "I have already reinstalled it, but the problem is still happening. "
    "This is quite frustrating because I need to check a payment today."
)

CLASSIFICATION_TEXT = (
    "The latest update is much faster and the new search is excellent."
)

CHAIN_TEXT = (
    "A customer reports that after the latest Android app update, the app "
    "crashes when opening recent transactions. Reinstalling did not help. "
    "They need to check a payment urgently."
)

REASONING_QUESTION = (
    "A support team receives 48 tickets on Monday. On Tuesday it receives "
    "25% fewer tickets than Monday. On Wednesday it receives 6 more tickets "
    "than Tuesday. How many tickets arrive across all three days?"
)


def build_detailed_prompt(text: str) -> str:
    """Build a prompt from explicit, independently editable components."""
    components = {
        "persona": "You are an experienced customer-support analyst.",
        "instruction": (
            "Summarise the customer's issue and identify the main thing "
            "they need help with."
        ),
        "context": (
            "This summary will be read by a support engineer before they "
            "investigate the issue."
        ),
        "format": (
            "Return exactly two bullet points: Issue and Customer need. "
            "Keep each bullet to one sentence."
        ),
        "audience": "The audience is a technical support engineer.",
        "tone": "Use neutral, concise and professional language.",
        "data": f"Customer message:\n{text}",
    }
    return "\n\n".join(
        f"{name.title()}: {value}" for name, value in components.items()
    )


def build_few_shot_messages(text: str, examples: int) -> list[dict[str, str]]:
    """Build zero-, one- or few-shot sentiment-classification messages."""
    examples_by_count = {
        0: [],
        1: [
            ("The delivery was late and nobody contacted me.", "negative"),
        ],
        3: [
            ("The delivery was late and nobody contacted me.", "negative"),
            ("The new dashboard is clear and easy to use.", "positive"),
            ("The package arrived yesterday.", "neutral"),
        ],
    }
    if examples not in examples_by_count:
        raise ValueError("examples must be 0, 1 or 3")

    messages = [
        {
            "role": "system",
            "content": (
                "Classify the sentiment of the supplied customer feedback. "
                "Reply with exactly one label: positive, negative or neutral."
            ),
        }
    ]
    for example_text, label in examples_by_count[examples]:
        messages.extend(
            [
                {"role": "user", "content": example_text},
                {"role": "assistant", "content": label},
            ]
        )
    messages.append({"role": "user", "content": text})
    return messages


def build_chain_messages(text: str) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Return a single-shot request and the two stages of a chained request."""
    single = [
        {
            "role": "user",
            "content": (
                "Read this customer report, identify the issue and customer "
                "need, then write a concise, empathetic response suggesting "
                "the next step. Do not claim the issue is fixed.\n\n"
                f"{text}"
            ),
        }
    ]
    first_stage = [
        {
            "role": "user",
            "content": (
                "Extract the technical issue, what the customer has tried, "
                "and what they need next. Use three short bullet points.\n\n"
                f"{text}"
            ),
        }
    ]
    return single, first_stage


def extract_final_answer(text: str) -> str:
    """Hide a Qwen-style internal thinking block and return the final answer."""
    closing_tag = "</think>"
    if closing_tag in text:
        return text.rsplit(closing_tag, 1)[1].strip()
    return text.strip()


class LocalChatModel:
    """Small wrapper around Transformers chat-template and generation APIs."""

    def __init__(self, model_id: str) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Device: {self.device}")
        print(f"Model: {model_id}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
        ).to(self.device)
        self.model.eval()

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        enable_thinking: bool = False,
        max_new_tokens: int = 180,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int = 20,
    ) -> str:
        """Generate a reply using the model's own chat template."""
        prompt_ids = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            return_tensors="pt",
        ).to(self.device)

        sampling = (
            {"temperature": 0.6, "top_p": 0.95}
            if enable_thinking
            else {"temperature": 0.7, "top_p": 0.8}
        )
        if temperature is not None:
            sampling["temperature"] = temperature
        if top_p is not None:
            sampling["top_p"] = top_p
        sampling["top_k"] = top_k
        with self.torch.inference_mode():
            output_ids = self.model.generate(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                **sampling,
            )

        new_tokens = output_ids[0, prompt_ids.shape[-1] :]
        response = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return extract_final_answer(response)


def run_generation(model: LocalChatModel) -> None:
    """Compare lower and higher temperature with other settings held constant."""
    messages = [
        {
            "role": "user",
            "content": (
                "Suggest one imaginative but usable name for an internal "
                "engineering tool that helps teams understand application "
                "localisation files. Return only the name."
            ),
        }
    ]
    for temperature in (0.2, 1.0):
        print(f"\n=== Temperature {temperature} (top_p=0.8, top_k=20) ===")
        print(
            model.generate(
                messages,
                temperature=temperature,
                top_p=0.8,
                top_k=20,
                max_new_tokens=40,
            )
        )


def run_components(model: LocalChatModel) -> None:
    print("\n=== Basic prompt ===")
    basic = [
        {
            "role": "user",
            "content": f"Summarise this customer message:\n{SAMPLE_TEXT}",
        }
    ]
    print(model.generate(basic))

    print("\n=== Structured prompt ===")
    detailed = [{"role": "user", "content": build_detailed_prompt(SAMPLE_TEXT)}]
    print(model.generate(detailed))


def run_few_shot(model: LocalChatModel) -> None:
    for count, label in ((0, "Zero-shot"), (1, "One-shot"), (3, "Few-shot")):
        print(f"\n=== {label} ({count} examples) ===")
        messages = build_few_shot_messages(CLASSIFICATION_TEXT, count)
        print(model.generate(messages, max_new_tokens=30))


def run_chain(model: LocalChatModel) -> None:
    single, first_stage = build_chain_messages(CHAIN_TEXT)

    print("\n=== One prompt: complete task ===")
    print(model.generate(single))

    print("\n=== Chained prompt: stage 1, extract the facts ===")
    extracted = model.generate(first_stage)
    print(extracted)

    print("\n=== Chained prompt: stage 2, write the response ===")
    second_stage = [
        {
            "role": "user",
            "content": (
                "Write a concise, empathetic customer response using the "
                "following extracted facts. Suggest the next step, but do "
                "not claim the issue is fixed.\n\n"
                f"{extracted}"
            ),
        }
    ]
    print(model.generate(second_stage))


def run_reasoning(model: LocalChatModel) -> None:
    messages = [
        {
            "role": "user",
            "content": (
                f"{REASONING_QUESTION}\n"
                "Give the numerical answer and a brief explanation."
            ),
        }
    ]
    print("\n=== Non-thinking mode ===")
    print(model.generate(messages, enable_thinking=False, max_new_tokens=160))

    print("\n=== Qwen3 thinking mode ===")
    print(
        model.generate(
            messages,
            enable_thinking=True,
            max_new_tokens=400,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Explore prompt-engineering techniques with Qwen3."
    )
    parser.add_argument(
        "--exercise",
        choices=("all", "generation", "components", "few-shot", "chain", "reasoning"),
        default="all",
        help="Exercise to run (default: all).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_ID,
        help=f"Hugging Face model ID (default: {DEFAULT_MODEL_ID}).",
    )
    return parser.parse_args()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    model = LocalChatModel(args.model)
    exercises: dict[str, Any] = {
        "generation": run_generation,
        "components": run_components,
        "few-shot": run_few_shot,
        "chain": run_chain,
        "reasoning": run_reasoning,
    }
    selected = exercises if args.exercise == "all" else {args.exercise: exercises[args.exercise]}
    for exercise in selected.values():
        exercise(model)


if __name__ == "__main__":
    main()
