from src.run import build_user_prompt


def test_build_user_prompt_contains_expected_fields() -> None:
    tokens = [{"text": "LONG", "bbox": [1, 2, 3, 4]}, {"text": "TP 50000", "bbox": [4, 5, 6, 7]}]
    prompt = build_user_prompt(tokens, "skipped")

    assert "OCR_PARSE_ERROR" in prompt
    assert "OCR_TOKENS_JSON" in prompt
    assert "LONG" in prompt
    assert "skipped" in prompt
    assert len(prompt) < 5000
