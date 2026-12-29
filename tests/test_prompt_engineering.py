from ai_engineering_lab.prompt_engineering.prompt_experiments import (
    build_detailed_prompt,
    build_few_shot_messages,
    build_chain_messages,
    extract_final_answer,
)


def test_detailed_prompt_includes_all_components():
    prompt = build_detailed_prompt("The app crashes.")
    for component in (
        "Persona:",
        "Instruction:",
        "Context:",
        "Format:",
        "Audience:",
        "Tone:",
        "Data:",
    ):
        assert component in prompt
    assert "The app crashes." in prompt


def test_few_shot_examples_have_expected_counts():
    assert len(build_few_shot_messages("A message", 0)) == 2
    assert len(build_few_shot_messages("A message", 1)) == 4
    assert len(build_few_shot_messages("A message", 3)) == 8


def test_few_shot_rejects_unsupported_example_count():
    try:
        build_few_shot_messages("A message", 2)
    except ValueError as error:
        assert "0, 1 or 3" in str(error)
    else:
        raise AssertionError("Expected ValueError")


def test_chain_returns_single_and_first_stage_prompts():
    single, first_stage = build_chain_messages("Customer report")
    assert "Customer report" in single[0]["content"]
    assert "Customer report" in first_stage[0]["content"]


def test_extract_final_answer_hides_thinking_block():
    assert extract_final_answer("<think>private trace</think>Final answer") == "Final answer"


def test_extract_final_answer_handles_plain_text():
    assert extract_final_answer("  Just an answer  ") == "Just an answer"
