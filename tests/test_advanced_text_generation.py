from langchain_core.messages import AIMessage, HumanMessage

from ai_engineering_lab.advanced_text_generation.agents import convert_usd_to_eur, lookup_demo_price
from ai_engineering_lab.advanced_text_generation.chains_and_memory import last_n_turns


def test_last_n_turns_keeps_only_requested_exchange_count():
    history = [HumanMessage(content="one"), AIMessage(content="one reply"),
               HumanMessage(content="two"), AIMessage(content="two reply"),
               HumanMessage(content="three"), AIMessage(content="three reply")]
    assert [message.content for message in last_n_turns(history, 2)] == [
        "two", "two reply", "three", "three reply"
    ]


def test_last_n_turns_zero_returns_empty_history():
    assert last_n_turns([HumanMessage(content="hello")], 0) == []


def test_last_n_turns_rejects_negative_count():
    try:
        last_n_turns([], -1)
    except ValueError as error:
        assert "zero or greater" in str(error)
    else:
        raise AssertionError("Expected ValueError")


def test_demo_price_lookup_is_explicitly_static():
    result = lookup_demo_price("MacBook Pro")
    assert result["price_usd"] == 2249.00
    assert result["source"] == "static demo fixture"


def test_demo_price_lookup_rejects_unknown_product():
    try:
        lookup_demo_price("Unknown product")
    except ValueError as error:
        assert "No demo price" in str(error)
    else:
        raise AssertionError("Expected ValueError")


def test_currency_conversion_uses_supplied_rate():
    assert convert_usd_to_eur(100, 0.85) == "USD 100.00 = EUR 85.00 (rate: 0.85 EUR per USD)"


def test_currency_conversion_rejects_invalid_values():
    for amount, rate in ((-1, 0.85), (100, 0), (100, -0.1)):
        try:
            convert_usd_to_eur(amount, rate)
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError")
