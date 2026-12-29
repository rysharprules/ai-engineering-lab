# Prompt engineering

## Reference

Jay Alammar and Maarten Grootendorst, [Hands-On Large Language Models](https://www.oreilly.com/library/view/hands-on-large-language/9781098150952/), Chapter 6, **Prompt Engineering**.

## What this experiment explores

Chapter 6 is about designing inputs to generative models, controlling how they generate text, and checking whether their outputs are suitable for an application. This experiment turns the chapter's main ideas into runnable comparisons.

The examples use **Qwen3-0.6B** and Hugging Face Transformers. It is a small model so the exercises remain practical on a CPU laptop as well as an NVIDIA GPU. It is not intended to demonstrate state-of-the-art answer quality.

### 1. Controlling generation

Compare lower and higher temperature settings while keeping `top_p` and `top_k` constant. This demonstrates how sampling affects the variety of possible continuations. The comparison is illustrative: the output is stochastic, so repeated runs can differ.

### 2. Prompt components

Compare a basic request to summarise a customer message with a more structured prompt containing:

- Persona
- Instruction
- Context
- Format
- Audience
- Tone
- Data

The detailed prompt is assembled from separate Python values so you can add, remove or reorder components. Compare the answers and decide which additions actually help.

### 3. In-context learning: zero-shot, one-shot and few-shot

Classify the same piece of customer feedback three times:

- **Zero-shot:** Only the instruction is provided.
- **One-shot:** One labelled example is included.
- **Few-shot:** Three labelled examples are included.

This demonstrates that examples are part of the input context. They do not update the model's weights; they guide its response for that particular request.

### 4. Prompt chaining

Compare one request that asks the model to analyse a customer report and write a response with a two-stage workflow:

1. Extract the issue, what the customer has tried, and what they need.
2. Pass that result into a second prompt that writes the customer response.

The chained version makes the intermediate result visible and gives the second stage a narrower task. It also introduces another model call and another opportunity for errors.

### 5. Reasoning mode

Qwen3 supports both non-thinking and thinking modes. The example asks the same arithmetic word problem in both modes and compares the final answers.

The thinking-mode response may take longer and use more tokens. The example deliberately prints only the final answer, not any internal thinking trace. Treat the explanation as model output, not proof that the answer is correct; verify the arithmetic independently.

This is a modern comparison to the chapter's chain-of-thought discussion. Simply appending "think step by step" is not a reliable substitute for a capable reasoning model.

### 6. Output verification: prompted JSON vs constrained JSON

Run the separate structured-output exercise:

- First, ask the model to return JSON and validate the result with Pydantic.
- Then, use [Outlines](https://dottxt-ai.github.io/outlines/latest/) with the same Pydantic model to constrain generation to the required structure.

The first approach asks the model to follow a format and checks afterwards. The second constrains token generation so the output follows the declared schema. Neither approach guarantees that the *meaning* of the generated values is factually correct.

## Setup

Complete the [shared setup](../../../README.md#shared-setup), including the PyTorch build appropriate for your machine.

From the repository root, install the optional dependency:

```bash
python -m pip install -e ".[prompt-engineering]"
```

The model is downloaded from Hugging Face on first run and cached locally. No paid API key is required.

## How to run

Run all prompt experiments:

```bash
python -m ai_engineering_lab.prompt_engineering.prompt_experiments
```

Run one exercise at a time:

```bash
python -m ai_engineering_lab.prompt_engineering.prompt_experiments --exercise generation\npython -m ai_engineering_lab.prompt_engineering.prompt_experiments --exercise components
python -m ai_engineering_lab.prompt_engineering.prompt_experiments --exercise few-shot
python -m ai_engineering_lab.prompt_engineering.prompt_experiments --exercise chain
python -m ai_engineering_lab.prompt_engineering.prompt_experiments --exercise reasoning
```

Use a different compatible Hugging Face model:

```bash
python -m ai_engineering_lab.prompt_engineering.prompt_experiments --model Qwen/Qwen3-1.7B
```

Compare prompted and constrained structured output:

```bash
python -m ai_engineering_lab.prompt_engineering.structured_output
```

The structured-output exercise also accepts `--model`. Outlines 1.x is used; older examples using `outlines.generate.json` are not compatible with this version.

## Differences from the book

| Book | This experiment |
| --- | --- |
| Microsoft Phi-3-mini | Qwen3-0.6B, a smaller newer model suitable for local experimentation. |
| Transformers text-generation pipeline | Direct model generation and explicit chat-template application, making the formatted prompt easier to inspect. |
| Prompted chain-of-thought | Compare Qwen3's native thinking and non-thinking modes; do not print internal thinking traces. |
| Self-consistency and tree-of-thought | Not implemented as full algorithms. They require repeated calls and add cost/complexity; the core learning objective is covered by the simpler reasoning comparison. |
| llama-cpp-python JSON grammar | Outlines 1.x with a Pydantic schema. |
| Example JSON printed to screen | Parse and validate the result with Pydantic. |

## Suggested experiments

1. Run the generation comparison several times. Then change only temperature, top_p or top_k at a time. Avoid changing everything simultaneously.
2. Change one prompt component at a time.\n3. Change the examples in the few-shot exercise. Try examples that are ambiguous or use different wording.
4. Change the order of the prompt components. See whether the result changes.
5. Compare the one-call and chained customer-response approaches. Does the intermediate extraction help, or does it lose useful detail?
6. Change the arithmetic problem and independently calculate the correct answer.
7. Add a field or permitted value to `SupportTicket`. Run the structured-output comparison again.
8. Deliberately ask for an invalid category. Observe the difference between a prompt-only request and constrained generation.

## What to learn

Prompt engineering is an iterative process, not a collection of magic phrases. Examples and structure can improve consistency, chaining can make complex work easier to manage, and constrained generation can make outputs easier for software to consume.

However, valid structure is not the same as correct content. A robust application still needs business-rule validation, error handling, and checks appropriate to the task.

The examples and tests have not been run on the target machines. The first run downloads the model and may take some time, especially on CPU.
