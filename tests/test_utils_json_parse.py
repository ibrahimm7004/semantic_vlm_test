from src.utils import parse_ocr_jsonl, safe_json_parse, salvage_partial_legacy_objects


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


def test_parse_ocr_jsonl_with_sentinel() -> None:
    raw = '\n'.join([
        '{"t":"BTC","b":[1,2,3,4]}',
        '{"t":"TP","b":[5,6,7,8]}',
        "__END__",
        '{"t":"IGNORED","b":[0,0,0,0]}',
    ])
    parsed = parse_ocr_jsonl(raw)
    assert len(parsed) == 2
    assert parsed[0]["t"] == "BTC"
    assert parsed[1]["b"] == [5, 6, 7, 8]


def test_parse_ocr_jsonl_truncated_still_returns_complete_lines() -> None:
    raw = '\n'.join([
        '{"t":"A","b":[1,2,3,4]}',
        '{"t":"B","b":[5,6,7,8]}',
        '{"t":"C","b":[9,10',
    ])
    parsed = parse_ocr_jsonl(raw)
    assert len(parsed) == 2
    assert [p["t"] for p in parsed] == ["A", "B"]


def test_salvage_partial_legacy_array_objects() -> None:
    raw = '[{"text":"X","bbox":[1,2,3,4]},{"text":"Y","bbox":[5,6,7,8]},{"text":"BROKEN","bbox":[9,10'
    parsed = salvage_partial_legacy_objects(raw)
    assert len(parsed) == 2
    assert parsed[0]["text"] == "X"
