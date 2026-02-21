from src.validate import enforce_numeric_grounding, normalize_and_validate_result


def _run_grounding_flow(result_obj: dict, ocr_tokens: list[dict], ocr_parse_ok: bool = True) -> dict:
    sent_count = len(ocr_tokens)
    normalized_1, _ = normalize_and_validate_result(result_obj)
    grounded, _ = enforce_numeric_grounding(
        normalized_1,
        ocr_tokens=ocr_tokens,
        ocr_parse_ok=ocr_parse_ok,
        sent_ocr_token_count=sent_count,
    )
    normalized_2, _ = normalize_and_validate_result(grounded)
    return normalized_2


def test_numeric_grounding_success_keeps_trade_plan() -> None:
    ocr_tokens = [
        {"text": "ENTRY 1.576", "bbox": [1, 1, 2, 2]},
        {"text": "STOP 1.494", "bbox": [1, 1, 2, 2]},
        {"text": "TARGET 1.681", "bbox": [1, 1, 2, 2]},
    ]
    result_obj = {
        "intent": {"label": "trade_plan", "confidence": 0.9, "evidence_keywords": []},
        "trade_plan": {"side": "buy", "entry": "1.576", "stop": "1.494", "targets": ["1.681"], "confidence": 0.7},
        "levels": {"supports": [], "resistances": [], "zones": []},
        "projection": None,
        "abstain_reasons": [],
        "debug": {"sent_ocr_token_count": len(ocr_tokens), "used_ocr_token_count": 999, "ocr_parse_ok": True},
    }
    out = _run_grounding_flow(result_obj, ocr_tokens)
    assert isinstance(out["trade_plan"], dict)
    assert out["debug"]["used_ocr_token_count"] == 3
    assert out["debug"]["used_ocr_token_count"] <= out["debug"]["sent_ocr_token_count"]


def test_numeric_grounding_failure_nulls_trade_plan() -> None:
    ocr_tokens = [
        {"text": "BTC", "bbox": [1, 1, 2, 2]},
        {"text": "USDT", "bbox": [1, 1, 2, 2]},
    ]
    result_obj = {
        "trade_plan": {"side": "buy", "entry": "1.576", "stop": "1.494", "targets": ["1.681"]},
        "levels": {"supports": [], "resistances": [], "zones": []},
        "projection": None,
        "abstain_reasons": [],
        "debug": {"sent_ocr_token_count": len(ocr_tokens), "used_ocr_token_count": 2, "ocr_parse_ok": True},
    }
    out = _run_grounding_flow(result_obj, ocr_tokens)
    assert out["trade_plan"] is None
    assert "not_ocr_grounded:trade_plan" in out["abstain_reasons"]


def test_used_count_invariant_used_lte_sent() -> None:
    ocr_tokens = [{"text": "100", "bbox": [1, 1, 2, 2]}]
    result_obj = {
        "trade_plan": {"side": "buy", "entry": "100", "stop": "90", "targets": ["110"]},
        "levels": {"supports": [], "resistances": [], "zones": []},
        "projection": None,
        "abstain_reasons": [],
        "debug": {"sent_ocr_token_count": 1, "used_ocr_token_count": 9999, "ocr_parse_ok": True},
    }
    out = _run_grounding_flow(result_obj, ocr_tokens)
    assert out["debug"]["used_ocr_token_count"] <= out["debug"]["sent_ocr_token_count"]


def test_levels_partial_drop_when_only_some_numbers_grounded() -> None:
    ocr_tokens = [{"text": "Support 100", "bbox": [1, 1, 2, 2]}]
    result_obj = {
        "trade_plan": None,
        "levels": {"supports": [100, 200], "resistances": [], "zones": []},
        "projection": None,
        "abstain_reasons": [],
        "debug": {"sent_ocr_token_count": 1, "used_ocr_token_count": 1, "ocr_parse_ok": True},
    }
    out = _run_grounding_flow(result_obj, ocr_tokens)
    assert out["levels"]["supports"] == [100.0]
    assert "not_ocr_grounded:levels" in out["abstain_reasons"]


def test_bbox_only_tokens_enforce_no_text_grounding_abstain() -> None:
    ocr_tokens = [
        {"text": "", "bbox": [1, 2, 3, 4]},
        {"text": "", "bbox": [5, 6, 7, 8]},
    ]
    result_obj = {
        "trade_plan": {"side": "buy", "entry": "100", "stop": "90", "targets": ["110"]},
        "levels": {"supports": [100], "resistances": [120], "zones": []},
        "projection": {"direction": "up", "waypoints": [105], "targets": [110]},
        "abstain_reasons": [],
        "debug": {"sent_ocr_token_count": len(ocr_tokens), "used_ocr_token_count": 2, "ocr_parse_ok": True},
    }
    out = _run_grounding_flow(result_obj, ocr_tokens)
    assert out["trade_plan"] is None
    assert out["projection"] is None
    assert out["levels"] == {"supports": [], "resistances": [], "zones": []}
    assert "no_ocr_grounding" in out["abstain_reasons"]
    assert out["debug"]["used_ocr_token_count"] == 0
