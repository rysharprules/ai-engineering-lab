# Advanced text generation

## Reference

Jay Alammar and Maarten Grootendorst, [Hands-On Large Language Models](https://www.oreilly.com/library/view/hands-on-large-language/9781098150952/), Chapter 7, **Advanced Text Generation Techniques and Tools**.

## What this chapter explores

Chapter 7 moves from prompting an LLM to building a system around it. The examples cover model I/O and quantisation, reusable chains, conversation memory, and agents that select and call tools.

The examples use current LangChain APIs and a local **Qwen3 4B** model through Ollama. The model runs locally; no paid model API is required. Qwen3 supports tool calling, and the 4B size is a more realistic starting point for agent experiments than the 0.6B model used in earlier chapters.

### 1. Model I/O: GGUF quantisation (optional)

The model_io.py script compares Q4_0 and Q8_0 GGUF versions of the same Qwen3-0.6B model using llama-cpp-python:

- Q4_0 uses fewer bits and a smaller model file.
- Q8_0 uses more bits and a larger model file, generally retaining more precision.
- Both answer the same prompt, so you can compare the outputs and measure load/generation time on your machine.

This is an illustration, not a rigorous quality benchmark. Generation speed depends on hardware, backend, context size and build configuration. The example defaults to CPU; GPU offload requires a compatible llama-cpp-python build.

### 2. Chains: composing model calls

The chains_and_memory.py script demonstrates:

- A simple reusable ChatPromptTemplate | ChatOllama | StrOutputParser chain.
- A sequential workflow that generates a title, character description and story in separate stages.

The sequential workflow uses LangChain Expression Language (LCEL) and RunnablePassthrough.assign to carry intermediate outputs forward. Each stage has a narrower task, and its output is visible to later stages. The trade-off is extra model calls and the possibility that an early mistake propagates.

### 3. Memory: buffer, window and summary

The memory exercise compares three ways of supplying conversation context:

- **Buffer:** pass the entire conversation history.
- **Window:** pass only the last two exchanges.
- **Summary:** ask the model to compress the full conversation, then answer using that summary.

The same fixed transcript is used for all three, making the comparison repeatable. The window deliberately drops the name and age from the beginning of the conversation. Summarisation reduces the context supplied to the answer step, but it costs an additional model call and may omit or distort details.

This keeps the book's three memory concepts but avoids the legacy ConversationBufferMemory, ConversationBufferWindowMemory and ConversationSummaryMemory classes. Modern LangChain agent memory is demonstrated through LangGraph checkpointers in the agent exercise.

### 4. Agents: model-selected tools

The agents.py script compares a fixed two-step workflow with an agent created using LangChain's create_agent:

1. Look up a MacBook Pro price in a tiny static demonstration catalogue.
2. Convert the returned USD amount to EUR using the exchange rate supplied by the user.

The fixed workflow always calls the functions in a predetermined order. The agent receives the same tools and decides when to call them. The output shows tool calls (**actions**) and tool results (**observations**), not hidden chain-of-thought.

The agent also uses InMemorySaver and a thread ID to retain a name and currency preference between turns. This is short-term, in-process memory: it is lost when the program exits. A production application would use a durable checkpointer and carefully manage retention, privacy and access controls.

The product price is deliberately fake/static and the exchange rate is supplied as input. This keeps the exercise reproducible and avoids presenting demo data as current market information. No web-search tool is included; retrieval and search systems are covered in the next chapter.

## Setup

Complete the [shared setup](../../../README.md#shared-setup). The Ollama examples in this chapter do not require PyTorch. Install the Chapter 7 dependencies:

```bash
python -m pip install -e ".[chapter-7]"
```

Install [Ollama](https://ollama.com/download) and pull the default model:

```bash
ollama pull qwen3:4b
```

Keep the Ollama service running while executing the examples. Qwen3 4B is a few-gigabyte model and should be comfortable on the RTX 3090. It can run on CPU too, but generation will be slower. To use a smaller model for the chain/memory exercises:

```bash
ollama pull qwen3:0.6b
```

Then pass --model qwen3:0.6b. The smaller model may be less reliable at following multi-stage instructions. Prefer 4B for the agent exercise because tool selection is more demanding.

## How to run

Run the chain and memory comparisons:

```bash
python -m ai_engineering_lab.advanced_text_generation.chains_and_memory
python -m ai_engineering_lab.advanced_text_generation.chains_and_memory --exercise chains
python -m ai_engineering_lab.advanced_text_generation.chains_and_memory --exercise memory
```

Run the agent:

```bash
python -m ai_engineering_lab.advanced_text_generation.agents
```

Override the Ollama model if required:

```bash
python -m ai_engineering_lab.advanced_text_generation.agents --model qwen3:8b
```

### Optional: GGUF quantisation exercise

Install llama-cpp-python separately because its native backend can require a hardware-specific build. For a CPU-only Windows setup, the current project documentation provides a prebuilt CPU wheel:

```bash
python -m pip install -e ".[chapter-7-gguf]" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

Then run:

```bash
python -m ai_engineering_lab.advanced_text_generation.model_io
```

The first run downloads the Q4 and Q8 model files from Hugging Face. They are cached for later runs. To run only one variant:

```bash
python -m ai_engineering_lab.advanced_text_generation.model_io --quantization q4
python -m ai_engineering_lab.advanced_text_generation.model_io --quantization q8
```

The default is CPU execution. For GPU acceleration, follow the current llama-cpp-python build instructions for your CUDA/toolchain combination, then pass --gpu-layers -1. Do not assume that a CPU wheel supports CUDA.

## Differences from the book

| Book | This experiment |
| --- | --- |
| Phi-3-mini FP16 GGUF | Qwen3-0.6B Q4_0 and Q8_0 GGUF variants for a direct quantisation comparison. |
| Older LangChain prompt/LLM chain APIs | Current LCEL composition using ChatPromptTemplate, runnables and output parsers. |
| ConversationBufferMemory and related legacy classes | Explicit buffer/window/summary context handling, plus modern LangGraph thread persistence for the agent. |
| ReAct text format with parsed Thought/Action/Observation | Native tool calling via create_agent; display tool calls and observations without exposing private reasoning. |
| GPT-3.5 and live web search | Local Qwen3 through Ollama and deterministic demo tools; no API key or network search required. |

## Suggested experiments

1. Run Q4 and Q8 on the same machine. Compare file sizes, load times, speed and answer quality. Keep in mind that a single prompt is not a formal quality test.
2. Change one prompt in the sequential chain. Inspect whether a weak title or character description affects the final story.
3. Change the number of retained turns in last_n_turns. Which facts disappear?
4. Inspect the generated summary. Does it preserve every detail you would need later?
5. Ask the agent a question that needs only one tool, then one that needs both. Check the displayed action/observation sequence.
6. Change the demo catalogue or conversion rate. Notice that the tool, not the LLM, performs the exact arithmetic.
7. Try a different Ollama model with tool-calling support and compare how reliably it selects tools.

## What to learn

Chains are application-defined workflows: the developer decides which steps run and in what order. Agents add a model-driven decision loop in which the model can choose tools and react to their results. Memory is not a hidden property of the model; it is context or state that the application stores and supplies again.

Tool calling does not make an answer automatically trustworthy. Validate tool arguments, constrain tool permissions, check returned data, handle failures and keep a human in the loop for consequential actions.

The examples and tests have not been run on the target machines. The first Ollama run downloads the model; the optional GGUF exercise downloads separate model files from Hugging Face.
