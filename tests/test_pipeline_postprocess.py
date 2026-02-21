from src.pipeline_postprocess import parse_ocr_output, sanitize_model_result, validate_and_enforce_grounding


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
    assert parsed["parse_strategy_used"] == "salvage_objects"
    assert parsed["salvaged_partial"] is True
    assert len(parsed["tokens"]) == 2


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
