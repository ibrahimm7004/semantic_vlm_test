from src.pipeline_postprocess import (
    build_ocr_diagnostics,
    parse_ocr_output,
    sanitize_model_result,
    validate_and_enforce_grounding,
)


def test_parse_ocr_output_jsonl_metadata() -> None:
    raw = '\n'.join([
        '{"t":"BTC","b":[1,2,3,4]}',
        '{"t":"TP","b":[5,6,7,8]}',
        "__END__",
    ])
    parsed = parse_ocr_output(raw)
    assert parsed["ocr_parse_ok"] is True
    assert parsed["ocr_error"] is None
    assert parsed["parse_strategy_used"] == "jsonl"
    assert parsed["ended_with_sentinel"] is True
    assert parsed["complete_lines_parsed"] == 2
    assert parsed["salvaged_partial"] is False


def test_parse_ocr_output_salvage_metadata() -> None:
    raw = '[{"text":"A","bbox":[1,2,3,4]},{"text":"B","bbox":[5,6,7,8]},{"text":"BROKEN","bbox":[9,10'
    parsed = parse_ocr_output(raw)
    assert parsed["ocr_parse_ok"] is True
    assert parsed["parse_strategy_used"] == "salvage"
    assert parsed["salvaged_partial"] is True
    assert len(parsed["tokens"]) == 2


def test_parse_ocr_output_array_and_fail_strategies() -> None:
    array_raw = '[{"t":"100","b":[1,2,3,4]}]'
    array_parsed = parse_ocr_output(array_raw)
    assert array_parsed["parse_strategy_used"] == "array"
    assert array_parsed["ocr_parse_ok"] is True

    array_strings_raw = '["ENTRY", "$123.45", "TP1"]'
    array_strings_parsed = parse_ocr_output(array_strings_raw)
    assert array_strings_parsed["parse_strategy_used"] == "array_strings"
    assert array_strings_parsed["ocr_parse_ok"] is True
    assert [t["t"] for t in array_strings_parsed["tokens"]] == ["ENTRY", "$123.45", "TP1"]

    fail_raw = '{"oops": true'
    fail_parsed = parse_ocr_output(fail_raw)
    assert fail_parsed["parse_strategy_used"] == "fail"


def test_parse_ocr_output_bbox_only_array_shape() -> None:
    raw = "[[1,2,3,4],[5,6,7,8]]"
    parsed = parse_ocr_output(raw)
    assert parsed["ocr_parse_ok"] is True
    assert parsed["parse_strategy_used"] == "array_bbox_only"
    assert parsed["ocr_has_text"] is False
    assert len(parsed["tokens"]) == 2
    assert all(token["t"] == "" for token in parsed["tokens"])
    assert all(isinstance(token["b"], list) and len(token["b"]) == 4 for token in parsed["tokens"])


def test_parse_ocr_output_bbox_only_salvage_on_truncated_raw() -> None:
    raw = "[[1,2,3,4],[5,6,7,8],[9,10"
    parsed = parse_ocr_output(raw)
    assert parsed["ocr_parse_ok"] is True
    assert parsed["parse_strategy_used"] == "array_bbox_only_salvage"
    assert parsed["ocr_has_text"] is False
    assert parsed["salvaged_partial"] is True
    assert len(parsed["tokens"]) == 2


def test_parse_ocr_output_bracket_list_fallback() -> None:
    raw = "[Ethereum / U.S. Dollar, 1h, COINBASE, USD, Target, 3,868.60]"
    parsed = parse_ocr_output(raw, max_items=10)
    assert parsed["ocr_parse_ok"] is True
    assert parsed["parse_strategy_used"] == "bracket_list_fallback"
    assert parsed["ocr_has_text"] is True
    assert parsed["tokens"]
    assert parsed["tokens"][0]["t"].startswith("Ethereum")


def test_ocr_diagnostics_counts_and_truncation_flags() -> None:
    raw = '\n'.join([
        '{"t":"$1,234.5","b":[1,2,3,4]}',
        '{"t":"ENTRY","b":[5,6,7,8]}',
        "__END__",
    ])
    parse_meta = parse_ocr_output(raw)
    tokens = [{"text": "1234.5", "bbox": [1, 2, 3, 4]}, {"text": "ENTRY", "bbox": [5, 6, 7, 8]}]
    diagnostics = build_ocr_diagnostics(
        raw_text=raw,
        tokens=tokens,
        parse_meta=parse_meta,
        ocr_meta={
            "model_name": "rootsautomation/GutenOCR-3B",
            "max_new_tokens": 4096,
            "max_items": 250,
            "temperature": 0,
            "top_p": 1,
            "prompt_version_ocr": "ocr_prompt_v1",
        },
    )
    assert diagnostics["ended_with_sentinel"] is True
    assert diagnostics["complete_lines_parsed"] == 2
    assert diagnostics["token_count_total"] == 2
    assert diagnostics["token_count_numeric_like"] == 1
    assert diagnostics["bbox_present_rate"] == 1.0


def test_ocr_diagnostics_array_strings_has_no_bbox_rate() -> None:
    raw = '["ENTRY", "$1,200", "TP"]'
    parse_meta = parse_ocr_output(raw)
    tokens = [
        {"text": "ENTRY", "bbox": None},
        {"text": "$1,200", "bbox": None},
        {"text": "TP", "bbox": None},
    ]
    diagnostics = build_ocr_diagnostics(
        raw_text=raw,
        tokens=tokens,
        parse_meta=parse_meta,
        ocr_meta={
            "model_name": "rootsautomation/GutenOCR-3B",
            "max_new_tokens": 4096,
            "max_items": 250,
            "temperature": 0,
            "top_p": 1,
            "prompt_version_ocr": "ocr_prompt_v1",
        },
    )
    assert diagnostics["parse_strategy_used"] == "array_strings"
    assert diagnostics["bbox_present_rate"] == 0.0
    assert diagnostics["token_count_total"] == 3
    assert diagnostics["token_count_numeric_like"] == 1


def test_ocr_diagnostics_bbox_only_has_no_text_and_bbox_rate() -> None:
    raw = "[[1,2,3,4],[5,6,7,8]]"
    parse_meta = parse_ocr_output(raw)
    tokens = [
        {"text": "", "bbox": [1, 2, 3, 4]},
        {"text": "", "bbox": [5, 6, 7, 8]},
    ]
    diagnostics = build_ocr_diagnostics(
        raw_text=raw,
        tokens=tokens,
        parse_meta=parse_meta,
        ocr_meta={
            "model_name": "rootsautomation/GutenOCR-3B",
            "max_new_tokens": 4096,
            "max_items": 150,
            "temperature": 0,
            "top_p": 1,
            "prompt_version_ocr": "ocr_prompt_v1",
        },
    )
    assert diagnostics["parse_strategy_used"] == "array_bbox_only"
    assert diagnostics["ocr_has_text"] is False
    assert diagnostics["bbox_present_rate"] == 1.0
    assert diagnostics["token_count_numeric_like"] == 0


def test_ocr_diagnostics_jsonl_truncated_without_sentinel() -> None:
    raw = '\n'.join([
        '{"t":"100","b":[1,2,3,4]}',
        '{"t":"200","b":[5,6,7,8]}',
        '{"t":"BROKEN","b":[9,10',
    ])
    parse_meta = parse_ocr_output(raw)
    diagnostics = build_ocr_diagnostics(
        raw_text=raw,
        tokens=[{"text": "100", "bbox": [1, 2, 3, 4]}, {"text": "200", "bbox": [5, 6, 7, 8]}],
        parse_meta=parse_meta,
        ocr_meta={
            "model_name": "rootsautomation/GutenOCR-3B",
            "max_new_tokens": 4096,
            "max_items": 250,
            "temperature": 0,
            "top_p": 1,
            "prompt_version_ocr": "ocr_prompt_v1",
        },
    )
    assert diagnostics["parse_strategy_used"] == "jsonl"
    assert diagnostics["ended_with_sentinel"] is False
    assert diagnostics["complete_lines_parsed"] > 0


def test_validate_trade_plan_consistency_invalidation() -> None:
    obj = sanitize_model_result(
        {
            "trade_plan": {"side": "buy", "entry": "100", "stop": "101", "targets": ["95"]},
            "levels": {"supports": [], "resistances": [], "zones": []},
            "projection": None,
            "abstain_reasons": [],
            "debug": {"used_ocr_token_count": 2},
        }
    )
    enforced, errors = validate_and_enforce_grounding(
        obj,
        sent_ocr_tokens=[{"text": "entry", "bbox": [0, 0, 1, 1]}],
        ocr_parse_ok=True,
    )
    assert enforced["trade_plan"] is None
    assert "trade_plan_inconsistent" in enforced["abstain_reasons"]
    assert "trade_plan_inconsistent" in errors
