import re
from typing import Any, Dict, List, Tuple

try:
    from .utils import parse_ocr_jsonl, safe_json_parse, salvage_partial_legacy_objects
except ImportError:
    from utils import parse_ocr_jsonl, safe_json_parse, salvage_partial_legacy_objects


def _normalize_single_token(item: Any) -> Dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    if "t" in item and "b" in item:
        text = str(item.get("t", "")).strip()
        bbox = item.get("b")
    elif "text" in item and "bbox" in item:
        text = str(item.get("text", "")).strip()
        bbox = item.get("bbox")
    else:
        return None
    if not isinstance(bbox, list) or len(bbox) != 4:
        return None
    try:
        bbox_nums = [int(round(float(v))) for v in bbox]
    except (TypeError, ValueError):
        return None
    return {"t": text, "b": bbox_nums}


def normalize_ocr_tokens_compact(parsed: Any, max_items: int | None = None) -> Tuple[List[Dict[str, Any]], str | None]:
    """Normalize OCR token arrays into compact token objects: {'t': str, 'b': [x1,y1,x2,y2]}."""
    if not isinstance(parsed, list):
        return [], "OCR output was not a JSON array."

    tokens: List[Dict[str, Any]] = []
    for item in parsed:
        normalized = _normalize_single_token(item)
        if normalized is None:
            continue
        tokens.append(normalized)
        if max_items is not None and max_items > 0 and len(tokens) >= max_items:
            break
    return tokens, None


def normalize_ocr_tokens_for_output(parsed: Any, max_items: int | None = None) -> Tuple[List[Dict[str, Any]], str | None]:
    """Normalize OCR token arrays into legacy output tokens: {'text': str, 'bbox': [x1,y1,x2,y2]}."""
    compact_tokens, err = normalize_ocr_tokens_compact(parsed, max_items=max_items)
    return compact_tokens_to_output_tokens(compact_tokens), err


def compact_tokens_to_output_tokens(tokens: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert compact OCR tokens to the legacy output shape expected by prompt/builders."""
    return [{"text": token["t"], "bbox": token["b"]} for token in tokens]


def parse_ocr_output(raw_text: str, max_items: int | None = None) -> Dict[str, Any]:
    """Parse OCR text with JSONL-first strategy, then array JSON, then salvage fallback."""
    ended_with_sentinel = any(line.strip() == "__END__" for line in raw_text.splitlines())

    jsonl_tokens = parse_ocr_jsonl(raw_text)
    if max_items is not None and max_items > 0:
        jsonl_tokens = jsonl_tokens[:max_items]
    if jsonl_tokens:
        return {
            "tokens": jsonl_tokens,
            "ocr_parse_ok": True,
            "ocr_error": None,
            "parse_strategy_used": "jsonl",
            "ended_with_sentinel": ended_with_sentinel,
            "complete_lines_parsed": len(jsonl_tokens),
            "salvaged_partial": False,
        }

    parsed = safe_json_parse(raw_text)
    array_tokens, _ = normalize_ocr_tokens_compact(parsed, max_items=max_items)
    if array_tokens:
        return {
            "tokens": array_tokens,
            "ocr_parse_ok": True,
            "ocr_error": None,
            "parse_strategy_used": "array_json",
            "ended_with_sentinel": ended_with_sentinel,
            "complete_lines_parsed": 0,
            "salvaged_partial": False,
        }

    salvaged = salvage_partial_legacy_objects(raw_text)
    salvage_tokens, _ = normalize_ocr_tokens_compact(salvaged, max_items=max_items)
    if salvage_tokens:
        return {
            "tokens": salvage_tokens,
            "ocr_parse_ok": True,
            "ocr_error": None,
            "parse_strategy_used": "salvage_objects",
            "ended_with_sentinel": ended_with_sentinel,
            "complete_lines_parsed": 0,
            "salvaged_partial": True,
        }

    return {
        "tokens": [],
        "ocr_parse_ok": False,
        "ocr_error": "ocr_parse_failed_jsonl_and_array",
        "parse_strategy_used": "none",
        "ended_with_sentinel": ended_with_sentinel,
        "complete_lines_parsed": 0,
        "salvaged_partial": False,
    }


def _to_number_if_safe(value: Any) -> Any:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        candidate = value.strip()
        if candidate.lower() == "null":
            return None
        compact = candidate.replace(",", "")
        compact = compact[1:] if compact.startswith("$") else compact
        if re.fullmatch(r"-?\d+(?:\.\d+)?", compact):
            return float(compact)
    return value


def sanitize_model_result(obj: Dict[str, Any]) -> Dict[str, Any]:
    """Coerce nullable and numeric-like fields into deterministic JSON-friendly types."""
    if not isinstance(obj, dict):
        return {}

    trade_plan = obj.get("trade_plan")
    if isinstance(trade_plan, str) and trade_plan.strip().lower() == "null":
        trade_plan = None
    if isinstance(trade_plan, dict):
        for key in ["side", "entry", "stop", "confidence"]:
            if key in trade_plan:
                val = trade_plan.get(key)
                if isinstance(val, str) and val.strip().lower() == "null":
                    trade_plan[key] = None
                elif key in {"entry", "stop", "confidence"}:
                    trade_plan[key] = _to_number_if_safe(val)
        targets = trade_plan.get("targets")
        if isinstance(targets, list):
            trade_plan["targets"] = [_to_number_if_safe(v) for v in targets]
        else:
            trade_plan["targets"] = []
        obj["trade_plan"] = trade_plan
    else:
        obj["trade_plan"] = None

    levels = obj.get("levels")
    if not isinstance(levels, dict):
        levels = {}
    for key in ["supports", "resistances", "zones"]:
        values = levels.get(key)
        if isinstance(values, list):
            levels[key] = [_to_number_if_safe(v) for v in values]
        else:
            levels[key] = []
    obj["levels"] = levels

    projection = obj.get("projection")
    if isinstance(projection, str) and projection.strip().lower() == "null":
        projection = None
    if isinstance(projection, dict):
        if isinstance(projection.get("direction"), str) and projection["direction"].strip().lower() == "null":
            projection["direction"] = None
        for key in ["waypoints", "targets"]:
            values = projection.get(key)
            if isinstance(values, list):
                projection[key] = [_to_number_if_safe(v) for v in values]
            else:
                projection[key] = []
        obj["projection"] = projection
    else:
        obj["projection"] = None

    abstain_reasons = obj.get("abstain_reasons")
    if not isinstance(abstain_reasons, list):
        abstain_reasons = []
    obj["abstain_reasons"] = [str(r) for r in abstain_reasons]

    debug = obj.get("debug")
    if not isinstance(debug, dict):
        debug = {}
    obj["debug"] = debug
    return obj


def validate_and_enforce_grounding(
    obj: Dict[str, Any],
    sent_ocr_tokens: List[Dict[str, Any]],
    ocr_parse_ok: bool,
) -> Tuple[Dict[str, Any], List[str]]:
    """Apply grounding/trade consistency rules and return validation errors."""
    validation_errors: List[str] = []
    debug = obj.setdefault("debug", {})
    sent_count = len(sent_ocr_tokens) if isinstance(sent_ocr_tokens, list) else 0
    _ = ocr_parse_ok
    used_count = debug.get("used_ocr_token_count", sent_count)
    if isinstance(used_count, str):
        stripped = used_count.strip()
        if re.fullmatch(r"-?\d+", stripped):
            used_count = int(stripped)
    if not isinstance(used_count, (int, float)):
        used_count = sent_count
        validation_errors.append("used_ocr_token_count_invalid")
    used_count = int(used_count)
    debug["used_ocr_token_count"] = used_count

    abstain_reasons = obj.setdefault("abstain_reasons", [])
    if not isinstance(abstain_reasons, list):
        abstain_reasons = []
        obj["abstain_reasons"] = abstain_reasons

    if used_count == 0:
        obj["trade_plan"] = None
        obj["levels"] = {"supports": [], "resistances": [], "zones": []}
        obj["projection"] = None
        if "no_ocr_grounding" not in abstain_reasons:
            abstain_reasons.append("no_ocr_grounding")

    trade_plan = obj.get("trade_plan")
    if isinstance(trade_plan, dict):
        side = trade_plan.get("side")
        side_norm = str(side).strip().lower() if isinstance(side, str) else ""
        entry = trade_plan.get("entry")
        stop = trade_plan.get("stop")
        targets = [t for t in trade_plan.get("targets", []) if isinstance(t, (int, float))]

        violated = False
        if side_norm in {"buy", "long"} and isinstance(entry, (int, float)) and isinstance(stop, (int, float)):
            if not stop < entry:
                violated = True
            if targets and not all(t > entry for t in targets):
                violated = True
        if side_norm in {"sell", "short"} and isinstance(entry, (int, float)) and isinstance(stop, (int, float)):
            if not stop > entry:
                violated = True
            if targets and not all(t < entry for t in targets):
                violated = True

        if violated:
            obj["trade_plan"] = None
            if "trade_plan_inconsistent" not in abstain_reasons:
                abstain_reasons.append("trade_plan_inconsistent")
            validation_errors.append("trade_plan_inconsistent")

    return obj, validation_errors


def build_hard_abstain_result(reason: str | None, debug_meta: Dict[str, Any]) -> Dict[str, Any]:
    """Build a deterministic abstain payload used when OCR grounding is unavailable."""
    reasons: List[str]
    if reason == "ocr_tokens_empty":
        reasons = ["ocr_tokens_empty"]
    elif reason == "skipped" or reason:
        reasons = ["ocr_parse_failed"]
    else:
        reasons = ["ocr_tokens_empty"]

    debug = {
        "used_ocr_token_count": 0,
        "model": debug_meta.get("model"),
        "ocr_parse_ok": False,
        "ocr_error": reason,
    }
    for key, value in debug_meta.items():
        if key not in debug:
            debug[key] = value

    return {
        "intent": {
            "label": "unknown_low_quality",
            "confidence": 0.1,
            "evidence_keywords": [],
        },
        "trade_plan": None,
        "levels": {"supports": [], "resistances": [], "zones": []},
        "projection": None,
        "notes": "Abstained because OCR grounding is unavailable.",
        "abstain_reasons": reasons,
        "debug": debug,
    }
