from src.validate import normalize_and_validate_result


def test_normalize_converts_null_strings_for_known_nullable_fields() -> None:
    obj = {
        "trade_plan": {"side": "buy", "entry": "null", "stop": "", "targets": ["null"], "confidence": "Null"},
        "projection": {"direction": "NULL", "waypoints": [""], "targets": ["null"]},
        "debug": {"sent_ocr_token_count": 2, "used_ocr_token_count": 2, "ocr_parse_ok": True},
    }
    normalized, _ = normalize_and_validate_result(obj)
    assert normalized["trade_plan"]["entry"] is None
    assert normalized["trade_plan"]["stop"] is None
    assert normalized["trade_plan"]["confidence"] is None
    assert normalized["trade_plan"]["targets"] == []
    assert normalized["projection"]["direction"] is None
    assert normalized["projection"]["waypoints"] == []
    assert normalized["projection"]["targets"] == []


def test_normalize_converts_numeric_strings() -> None:
    obj = {
        "trade_plan": {"side": "buy", "entry": "100.5", "stop": "90", "targets": ["110", "120.25"], "confidence": "0.8"},
        "levels": {"supports": ["88.5"], "resistances": ["130"], "zones": ["not-a-zone", "77.7"]},
        "projection": {"direction": "up", "waypoints": ["101", "105.5"], "targets": ["130"]},
        "debug": {"sent_ocr_token_count": 3, "used_ocr_token_count": 3, "ocr_parse_ok": True},
    }
    normalized, _ = normalize_and_validate_result(obj)
    assert normalized["trade_plan"]["entry"] == 100.5
    assert normalized["trade_plan"]["stop"] == 90.0
    assert normalized["trade_plan"]["targets"] == [110.0, 120.25]
    assert normalized["levels"]["supports"] == [88.5]
    assert normalized["levels"]["resistances"] == [130.0]
    assert normalized["levels"]["zones"] == [77.7]
    assert normalized["projection"]["waypoints"] == [101.0, 105.5]


def test_trade_plan_consistency_invalidates_plan() -> None:
    obj = {
        "trade_plan": {"side": "buy", "entry": "100", "stop": "110", "targets": ["120"]},
        "abstain_reasons": [],
        "debug": {"sent_ocr_token_count": 4, "used_ocr_token_count": 4, "ocr_parse_ok": True},
    }
    normalized, errors = normalize_and_validate_result(obj)
    assert normalized["trade_plan"] is None
    assert "trade_plan_inconsistent" in normalized["abstain_reasons"]
    assert "trade_plan_inconsistent" in errors


def test_no_ocr_grounding_enforces_nulls_and_empties() -> None:
    obj = {
        "trade_plan": {"side": "sell", "entry": "100", "stop": "110", "targets": ["90"]},
        "levels": {"supports": ["95"], "resistances": ["120"], "zones": [{"a": 1}]},
        "projection": {"direction": "down", "waypoints": ["98"], "targets": ["80"]},
        "debug": {"sent_ocr_token_count": 5, "used_ocr_token_count": 0, "ocr_parse_ok": True},
    }
    normalized, _ = normalize_and_validate_result(obj)
    assert normalized["trade_plan"] is None
    assert normalized["projection"] is None
    assert normalized["levels"] == {"supports": [], "resistances": [], "zones": []}
    assert "no_ocr_grounding" in normalized["abstain_reasons"]


def test_debug_fields_are_stable_and_typed() -> None:
    obj = {
        "intent": {"label": "levels_map", "confidence": "0.4", "evidence_keywords": [1, "abc"]},
        "debug": {
            "vlm_provider": "friendli",
            "vlm_model": "depemikqp6eh783",
            "vlm_base_url": "https://api.friendli.ai/dedicated/v1",
            "ocr_engine": "gutenocr",
            "prompt_version_vlm": "vlm_prompt_v1",
            "prompt_version_ocr": "ocr_prompt_v1",
            "ocr_parse_ok": True,
            "ocr_error": "",
            "sent_ocr_token_count": "7",
            "used_ocr_token_count": "3",
            "validation_errors": "bad-type",
            "model": "depemikqp6eh783",
        },
    }
    normalized, errors = normalize_and_validate_result(obj)
    debug = normalized["debug"]
    assert debug["vlm_provider"] == "friendli"
    assert debug["vlm_model"] == "depemikqp6eh783"
    assert debug["vlm_base_url"] == "https://api.friendli.ai/dedicated/v1"
    assert debug["ocr_engine"] == "gutenocr"
    assert debug["prompt_version_vlm"] == "vlm_prompt_v1"
    assert debug["prompt_version_ocr"] == "ocr_prompt_v1"
    assert debug["ocr_parse_ok"] is True
    assert debug["ocr_error"] is None
    assert debug["sent_ocr_token_count"] == 7
    assert debug["used_ocr_token_count"] == 3
    assert isinstance(debug["validation_errors"], list)
    assert errors == []
