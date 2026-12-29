"""Explore LangChain composition and conversation-memory strategies."""

import argparse
from collections.abc import Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama

DEFAULT_MODEL = "qwen3:4b"


def last_n_turns(history: Sequence[BaseMessage], turns: int) -> list[BaseMessage]:
    """Return at most the last N user/assistant exchanges."""
    if turns < 0:
        raise ValueError("turns must be zero or greater")
    return list(history[-(turns * 2):]) if turns else []


def format_history(history: Sequence[BaseMessage]) -> str:
    """Render messages as a compact transcript for a summary prompt."""
    lines = []
    for message in history:
        speaker = "Human" if isinstance(message, HumanMessage) else "Assistant"
        lines.append(f"{speaker}: {message.content}")
    return "\\n".join(lines)


def run_chains(model: ChatOllama) -> None:
    """Compare a simple LCEL chain with a sequential multi-stage chain."""
    parser = StrOutputParser()
    simple_prompt = ChatPromptTemplate.from_messages(
        [("system", "You are a concise creative-writing assistant."),
         ("human", "Suggest an original story premise about: {topic}")]
    )
    simple_chain = simple_prompt | model | parser
    print("\\n=== Single prompt chain ===")
    print(simple_chain.invoke({"topic": "an abandoned lighthouse that receives messages from the future"}))

    title_prompt = ChatPromptTemplate.from_template(
        "Create a short, memorable title for a story based on this premise. "
        "Return only the title.\\n\\nPremise: {summary}"
    )
    character_prompt = ChatPromptTemplate.from_template(
        "Describe the main character in two sentences.\\n"
        "Story premise: {summary}\\nTitle: {title}"
    )
    story_prompt = ChatPromptTemplate.from_template(
        "Write one concise paragraph for this story.\\n"
        "Premise: {summary}\\nTitle: {title}\\nMain character: {character}"
    )
    title_chain = title_prompt | model | parser
    character_chain = character_prompt | model | parser
    story_text_chain = story_prompt | model | parser
    sequential_chain = (
        RunnablePassthrough.assign(title=title_chain)
        | RunnablePassthrough.assign(character=character_chain)
        | RunnablePassthrough.assign(story=story_text_chain)
    )
    print("\\n=== Sequential chain: visible intermediate results ===")
    result = sequential_chain.invoke(
        {"summary": "A lighthouse keeper begins receiving letters written one day in the future."}
    )
    for key in ("title", "character", "story"):
        print(f"\\n{key.title()}:\\n{result[key]}")


def run_memory(model: ChatOllama) -> None:
    """Compare full, windowed and summarised conversation context."""
    history: list[BaseMessage] = [
        HumanMessage(content="My name is Maarten and I am 33 years old."),
        AIMessage(content="Nice to meet you, Maarten."),
        HumanMessage(content="I work as a software developer."),
        AIMessage(content="That sounds interesting."),
        HumanMessage(content="My favourite programming language is Python."),
        AIMessage(content="Python is a popular and versatile language."),
        HumanMessage(content="I enjoy hiking at the weekend."),
        AIMessage(content="That sounds like a good way to unwind."),
    ]
    question = "What is my name and how old am I?"
    parser = StrOutputParser()
    history_prompt = ChatPromptTemplate.from_messages(
        [("system", "Answer using only facts present in the conversation. If a fact is absent, say so."),
         MessagesPlaceholder("history"), ("human", "{question}")]
    )
    history_chain = history_prompt | model | parser
    print("\\n=== Full conversation buffer ===")
    print(f"Context messages: {len(history)}")
    print(history_chain.invoke({"history": history, "question": question}))

    recent_history = last_n_turns(history, turns=2)
    print("\\n=== Windowed buffer (last two exchanges) ===")
    print(f"Context messages: {len(recent_history)}")
    print(history_chain.invoke({"history": recent_history, "question": question}))

    summary_prompt = ChatPromptTemplate.from_messages(
        [("system", "Summarise the conversation, preserving specific facts such as names, ages and preferences."),
         ("human", "Conversation:\\n{transcript}\\n\\nReturn a concise factual summary.")]
    )
    summary_chain = summary_prompt | model | parser
    summary = summary_chain.invoke({"transcript": format_history(history)})
    summary_answer_prompt = ChatPromptTemplate.from_messages(
        [("system", "Answer using only this conversation summary. If a fact is absent, say so.\\nSummary: {summary}"),
         ("human", "{question}")]
    )
    summary_answer_chain = summary_answer_prompt | model | parser
    print("\\n=== Summary memory ===")
    print(f"Summary ({len(summary)} characters): {summary}")
    print(summary_answer_chain.invoke({"summary": summary, "question": question}))


def main() -> None:
    parser = argparse.ArgumentParser(description="Explore chains and conversation memory.")
    parser.add_argument("--exercise", choices=("all", "chains", "memory"), default="all")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model name (default: {DEFAULT_MODEL}).")
    args = parser.parse_args()
    model = ChatOllama(model=args.model, temperature=0, reasoning=False, num_predict=350)
    if args.exercise in ("all", "chains"):
        run_chains(model)
    if args.exercise in ("all", "memory"):
        run_memory(model)


if __name__ == "__main__":
    main()
