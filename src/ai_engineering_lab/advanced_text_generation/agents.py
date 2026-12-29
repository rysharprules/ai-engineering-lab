"""Build a local tool-calling agent with thread-level memory."""

import argparse
import json

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver

DEFAULT_MODEL = "qwen3:4b"
DEMO_PRICES_USD = {"macbook pro": 2249.00, "wireless headphones": 199.00}


def lookup_demo_price(product_name: str) -> dict[str, str | float]:
    """Return a price from a tiny fixed demonstration catalogue, not live pricing."""
    key = product_name.strip().lower()
    if key not in DEMO_PRICES_USD:
        raise ValueError(f"No demo price is available for {product_name!r}.")
    return {"product": product_name, "price_usd": DEMO_PRICES_USD[key], "source": "static demo fixture"}


def convert_usd_to_eur(amount_usd: float, eur_per_usd: float) -> str:
    """Convert a USD amount using the exchange rate supplied by the caller."""
    if amount_usd < 0 or eur_per_usd <= 0:
        raise ValueError("amount_usd must be non-negative and eur_per_usd must be positive")
    return f"USD {amount_usd:,.2f} = EUR {amount_usd * eur_per_usd:,.2f} (rate: {eur_per_usd} EUR per USD)"


@tool
def product_price(product_name: str) -> str:
    """Look up a product's price in the fixed demo catalogue. This is not live pricing."""
    return json.dumps(lookup_demo_price(product_name))


@tool
def currency_conversion(amount_usd: float, eur_per_usd: float) -> str:
    """Convert a USD amount to EUR using the exchange rate supplied in the question."""
    return convert_usd_to_eur(amount_usd, eur_per_usd)


def show_agent_trace(messages: list[object]) -> None:
    """Display tool requests and observations, but never private reasoning traces."""
    for message in messages:
        for call in getattr(message, "tool_calls", []):
            print(f"Action: {call['name']}({call['args']})")
        if getattr(message, "type", None) == "tool":
            print(f"Observation: {message.content}")


def run(model_name: str) -> None:
    print("=== Fixed workflow (application chooses the steps) ===")
    price = lookup_demo_price("MacBook Pro")
    print(f"Step 1 result: {price}")
    print(f"Step 2 result: {convert_usd_to_eur(float(price['price_usd']), 0.85)}")

    model = ChatOllama(model=model_name, temperature=0, reasoning=False, num_predict=500)
    agent = create_agent(
        model=model,
        tools=[product_price, currency_conversion],
        system_prompt=(
            "You are a careful assistant. For product-price questions, use the "
            "product_price tool. For conversions, use currency_conversion with "
            "the exact amount returned by product_price and the rate supplied "
            "by the user. The catalogue contains demonstration data, not live prices."
        ),
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "chapter-7-demo"}}
    print("\\n=== Agent with thread memory and tool use ===")
    first = agent.invoke(
        {"messages": [{"role": "user", "content": "My name is Maarten and I prefer prices in EUR. Please remember that."}]},
        config,
    )
    print(f"Assistant: {first['messages'][-1].content}")
    result = agent.invoke(
        {"messages": [{"role": "user", "content": (
            "What is my name and preferred currency? Look up the demo MacBook Pro "
            "price and convert it using 0.85 EUR per USD. You must use the "
            "product_price tool first and then currency_conversion with its returned price."
        )}]},
        config,
    )
    show_agent_trace(result["messages"])
    print(f"\\nFinal answer: {result['messages'][-1].content}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Explore tool-calling agents with local Ollama.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model name (default: {DEFAULT_MODEL}).")
    run(parser.parse_args().model)


if __name__ == "__main__":
    main()
