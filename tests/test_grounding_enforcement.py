from src.pipeline_postprocess import (
    build_hard_abstain_result,
    sanitize_model_result,
    validate_and_enforce_grounding,
)


def test_hard_abstain_output_shape_when_ocr_missing() -> None:
    analysis = build_hard_abstain_result(
        reason="ocr_parse_failed_jsonl_and_array",
        debug_meta={"model": "dep123"},
    )
    assert analysis["intent"]["label"] == "unknown_low_quality"
    assert analysis["trade_plan"] is None
    assert analysis["projection"] is None
    assert analysis["levels"] == {"supports": [], "resistances": [], "zones": []}
    assert "ocr_parse_failed" in analysis["abstain_reasons"]


def test_sanitize_and_enforce_grounding_rules() -> None:
    raw = {
        "intent": {"label": "trade_plan", "confidence": 0.9, "evidence_keywords": []},
        "trade_plan": {
            "side": "buy",
            "entry": "100.5",
            "stop": "101.0",
            "targets": ["110", "null"],
            "confidence": "0.7",
        },
        "levels": {"supports": ["90.1"], "resistances": ["null"], "zones": []},
        "projection": {"direction": "null", "waypoints": ["105"], "targets": ["115"]},
        "abstain_reasons": [],
        "debug": {"used_ocr_token_count": "0"},
    }
    sanitized = sanitize_model_result(raw)
    assert sanitized["trade_plan"]["entry"] == 100.5
    assert sanitized["trade_plan"]["targets"][0] == 110.0
    assert sanitized["trade_plan"]["targets"][1] is None
    assert sanitized["levels"]["supports"][0] == 90.1
    assert sanitized["projection"]["direction"] is None

    enforced, validation_errors = validate_and_enforce_grounding(
        sanitized,
        sent_ocr_tokens=[],
        ocr_parse_ok=False,
    )
    assert enforced["trade_plan"] is None
    assert enforced["projection"] is None
    assert enforced["levels"] == {"supports": [], "resistances": [], "zones": []}
    assert "no_ocr_grounding" in enforced["abstain_reasons"]
    assert "trade_plan_inconsistent" not in enforced["abstain_reasons"]
    assert validation_errors == []
