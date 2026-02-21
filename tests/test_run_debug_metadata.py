from src.pipeline_postprocess import build_evidence_snippet
from src.run import build_canonical_debug
from src.validate import normalize_and_validate_result


def test_result_debug_fields_and_no_token_leak() -> None:
    snippet = build_evidence_snippet(
        [{"t": "ENTRY", "b": [1, 2, 3, 4]}, {"t": "$123.45", "b": [5, 6, 7, 8]}],
        max_items=10,
    )
    debug = build_canonical_debug(
        vlm_model="depemikqp6eh783",
        vlm_base_url="https://api.friendli.ai/dedicated/v1",
        prompt_version_vlm="vlm_prompt_v1",
        prompt_version_ocr="ocr_prompt_v1",
        ocr_parse_ok=True,
        ocr_error=None,
        ocr_has_text=True,
        parse_strategy_used="array_strings",
        sent_ocr_token_count=2,
        used_ocr_token_count=1,
        evidence_snippet=snippet,
    )
    obj = {
        "intent": {"label": "levels_map", "confidence": 0.7, "evidence_keywords": []},
        "trade_plan": None,
        "levels": {"supports": [], "resistances": [], "zones": []},
        "projection": None,
        "notes": "",
        "abstain_reasons": [],
        "debug": debug,
    }
    normalized, errors = normalize_and_validate_result(obj)
    out_debug = normalized["debug"]
    assert out_debug["vlm_provider"] == "friendli"
    assert out_debug["vlm_model"] == "depemikqp6eh783"
    assert out_debug["vlm_base_url"] == "https://api.friendli.ai/dedicated/v1"
    assert out_debug["ocr_engine"] == "gutenocr"
    assert out_debug["prompt_version_vlm"] == "vlm_prompt_v1"
    assert out_debug["prompt_version_ocr"] == "ocr_prompt_v1"
    assert out_debug["grounding_policy"].startswith("hard_abstain_on_empty_ocr")
    assert out_debug["ocr_has_text"] is True
    assert out_debug["parse_strategy_used"] == "array_strings"
    assert out_debug["sent_ocr_token_count"] == 2
    assert out_debug["used_ocr_token_count"] == 1
    assert out_debug["evidence_snippet"] == ["$123.45"]
    assert "FRIENDLI_TOKEN" not in str(out_debug)
    assert "flp_" not in str(out_debug)
    assert errors == []
