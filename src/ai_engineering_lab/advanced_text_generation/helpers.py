"""Pure helpers shared by Chapter 7 experiments and unit tests."""

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")
DEMO_PRICES_USD = {"macbook pro": 2249.00, "wireless headphones": 199.00}


def last_n_turns(history: Sequence[T], turns: int) -> list[T]:
    """Return at most the last N user/assistant exchanges."""
    if turns < 0:
        raise ValueError("turns must be zero or greater")
    return list(history[-(turns * 2):]) if turns else []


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
