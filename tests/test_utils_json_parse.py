from src.utils import safe_json_parse


def test_safe_json_parse_pure_array_json() -> None:
    text = '[{"text":"BTC","bbox":[1,2,3,4]}]'
    parsed = safe_json_parse(text)
    assert isinstance(parsed, list)
    assert parsed[0]["text"] == "BTC"


def test_safe_json_parse_array_inside_fenced_block() -> None:
    text = """```json
[
  {"text":"ETH","bbox":[10,20,30,40]}
]
```"""
    parsed = safe_json_parse(text)
    assert isinstance(parsed, list)
    assert parsed[0]["bbox"] == [10, 20, 30, 40]


def test_safe_json_parse_leading_and_trailing_text() -> None:
    text = 'OCR result below: [{"text":"SL","bbox":[5,6,7,8]}] end.'
    parsed = safe_json_parse(text)
    assert isinstance(parsed, list)
    assert parsed[0]["text"] == "SL"
