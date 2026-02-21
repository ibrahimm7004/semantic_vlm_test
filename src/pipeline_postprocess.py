import re
from typing import Any, Dict, List, Tuple

try:
    from .utils import parse_ocr_jsonl, safe_json_parse, salvage_partial_legacy_objects
except ImportError:
    from utils import parse_ocr_jsonl, safe_json_parse, salvage_partial_legacy_objects


def _normalize_single_token(item: Any) -> Dict[str, Any] | None:
    if isinstance(item, str):
        text = item.strip()
        if not text:
            return None
        return {"t": text, "b": None}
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


def _normalize_bbox_array(item: Any) -> List[int] | None:
    if not isinstance(item, list) or len(item) != 4:
        return None
    try:
        bbox_nums = [int(round(float(v))) for v in item]
    except (TypeError, ValueError):
        return None
    return bbox_nums


def _all_bbox_arrays(items: Any) -> bool:
    if not isinstance(items, list) or not items:
        return False
    return all(_normalize_bbox_array(item) is not None for item in items)


def _build_bbox_only_tokens(items: List[Any], max_items: int | None = None) -> List[Dict[str, Any]]:
    tokens: List[Dict[str, Any]] = []
    for item in items:
        bbox = _normalize_bbox_array(item)
        if bbox is None:
            continue
        # Keep empty text so downstream grounding treats this as no text evidence.
        tokens.append({"t": "", "b": bbox})
        if max_items is not None and max_items > 0 and len(tokens) >= max_items:
            break
    return tokens


def _salvage_bbox_arrays(raw_text: str, max_items: int | None = None) -> List[Dict[str, Any]]:
    pattern = re.compile(
        r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]"
    )
    tokens: List[Dict[str, Any]] = []
    for match in pattern.finditer(raw_text):
        try:
            bbox = [int(round(float(match.group(i)))) for i in range(1, 5)]
        except (TypeError, ValueError):
            continue
        tokens.append({"t": "", "b": bbox})
        if max_items is not None and max_items > 0 and len(tokens) >= max_items:
            break
    return tokens


def _parse_bracket_list_fallback(raw_text: str, max_items: int | None = None) -> List[Dict[str, Any]]:
    candidate = raw_text.strip()
    if not candidate.startswith("[") or "," not in candidate:
        return []
    inner = candidate[1:]
    if inner.endswith("]"):
        inner = inner[:-1]
    items = [part.strip() for part in inner.split(",")]
    tokens: List[Dict[str, Any]] = []
    for item in items:
        if not item:
            continue
        tokens.append({"t": item, "b": None})
        if max_items is not None and max_items > 0 and len(tokens) >= max_items:
            break
    return tokens


def _has_text_evidence(tokens: List[Dict[str, Any]]) -> bool:
    for token in tokens:
        if not isinstance(token, dict):
            continue
        text = str(token.get("t", "")).strip()
        if text:
            return True
    return False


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
            "ocr_has_text": _has_text_evidence(jsonl_tokens),
            "parse_strategy_used": "jsonl",
            "ended_with_sentinel": ended_with_sentinel,
            "complete_lines_parsed": len(jsonl_tokens),
            "salvaged_partial": False,
        }

    parsed = safe_json_parse(raw_text)
    if isinstance(parsed, list) and parsed and all(isinstance(item, str) for item in parsed):
        string_tokens: List[Dict[str, Any]] = []
        for item in parsed:
            text = item.strip()
            if not text:
                continue
            string_tokens.append({"t": text, "b": None})
            if max_items is not None and max_items > 0 and len(string_tokens) >= max_items:
                break
        if string_tokens:
            return {
                "tokens": string_tokens,
                "ocr_parse_ok": True,
                "ocr_error": None,
                "ocr_has_text": True,
                "parse_strategy_used": "array_strings",
                "ended_with_sentinel": False,
                "complete_lines_parsed": 0,
                "salvaged_partial": False,
            }

    if _all_bbox_arrays(parsed):
        bbox_only_tokens = _build_bbox_only_tokens(parsed, max_items=max_items)
        return {
            "tokens": bbox_only_tokens,
            "ocr_parse_ok": True,
            "ocr_error": None,
            "ocr_has_text": False,
            "parse_strategy_used": "array_bbox_only",
            "ended_with_sentinel": False,
            "complete_lines_parsed": 0,
            "salvaged_partial": False,
        }

    array_tokens, _ = normalize_ocr_tokens_compact(parsed, max_items=max_items)
    if array_tokens:
        return {
            "tokens": array_tokens,
            "ocr_parse_ok": True,
            "ocr_error": None,
            "ocr_has_text": _has_text_evidence(array_tokens),
            "parse_strategy_used": "array",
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
            "ocr_has_text": _has_text_evidence(salvage_tokens),
            "parse_strategy_used": "salvage",
            "ended_with_sentinel": ended_with_sentinel,
            "complete_lines_parsed": 0,
            "salvaged_partial": True,
        }

    bbox_salvage_tokens = _salvage_bbox_arrays(raw_text, max_items=max_items)
    if bbox_salvage_tokens:
        return {
            "tokens": bbox_salvage_tokens,
            "ocr_parse_ok": True,
            "ocr_error": None,
            "ocr_has_text": False,
            "parse_strategy_used": "array_bbox_only_salvage",
            "ended_with_sentinel": False,
            "complete_lines_parsed": 0,
            "salvaged_partial": True,
        }

    bracket_tokens = _parse_bracket_list_fallback(raw_text, max_items=max_items)
    if bracket_tokens:
        return {
            "tokens": bracket_tokens,
            "ocr_parse_ok": True,
            "ocr_error": None,
            "ocr_has_text": True,
            "parse_strategy_used": "bracket_list_fallback",
            "ended_with_sentinel": False,
            "complete_lines_parsed": 0,
            "salvaged_partial": False,
        }

    return {
        "tokens": [],
        "ocr_parse_ok": False,
        "ocr_error": "ocr_parse_failed_jsonl_and_array",
        "ocr_has_text": False,
        "parse_strategy_used": "fail",
        "ended_with_sentinel": ended_with_sentinel,
        "complete_lines_parsed": 0,
        "salvaged_partial": False,
    }


def is_numeric_like_text(text: str) -> bool:
    candidate = (text or "").strip().replace(",", "")
    if candidate.startswith("$"):
        candidate = candidate[1:]
    return bool(re.fullmatch(r"-?\d+(?:\.\d+)?", candidate))


def is_valid_bbox(value: Any) -> bool:
    if not isinstance(value, list) or len(value) != 4:
        return False
    for item in value:
        if not isinstance(item, int) or item < 0:
            return False
    return True


def build_evidence_snippet(tokens: List[Dict[str, Any]], max_items: int = 10) -> List[str]:
    token_texts: List[str] = []
    for token in tokens:
        if not isinstance(token, dict):
            continue
        candidate = token.get("t", "")
        text = str(candidate).strip()
        if text:
            token_texts.append(text)
    token_texts = [t for t in token_texts if t]
    numeric_first = [t for t in token_texts if is_numeric_like_text(t)]
    if numeric_first:
        return numeric_first[:max_items]
    return token_texts[:max_items]


def build_ocr_diagnostics(
    *,
    raw_text: str,
    tokens: List[Dict[str, Any]],
    parse_meta: Dict[str, Any] | None,
    ocr_meta: Dict[str, Any],
    parse_strategy_override: str | None = None,
    head_tail_chars: int = 500,
) -> Dict[str, Any]:
    safe_raw = raw_text or ""
    safe_tokens = tokens if isinstance(tokens, list) else []
    strategy = parse_strategy_override
    if not strategy:
        strategy = str((parse_meta or {}).get("parse_strategy_used", "fail"))

    total = len(safe_tokens)
    numeric_like = 0
    bbox_valid = 0
    for token in safe_tokens:
        if not isinstance(token, dict):
            continue
        if is_numeric_like_text(str(token.get("text", ""))):
            numeric_like += 1
        if is_valid_bbox(token.get("bbox")):
            bbox_valid += 1

    return {
        "raw_len_chars": len(safe_raw),
        "raw_head": safe_raw[:head_tail_chars],
        "raw_tail": safe_raw[-head_tail_chars:] if safe_raw else "",
        "parse_strategy_used": strategy,
        "ocr_has_text": bool((parse_meta or {}).get("ocr_has_text", total > 0)),
        "ended_with_sentinel": bool((parse_meta or {}).get("ended_with_sentinel", False)),
        "complete_lines_parsed": int((parse_meta or {}).get("complete_lines_parsed", 0)),
        "salvaged_partial": bool((parse_meta or {}).get("salvaged_partial", False)),
        "token_count_total": total,
        "token_count_numeric_like": numeric_like,
        "bbox_present_rate": (bbox_valid / total) if total else 0.0,
        "ocr_meta": {
            "model_name": str(ocr_meta.get("model_name", "")),
            "max_new_tokens": int(ocr_meta.get("max_new_tokens", 0)),
            "max_items": int(ocr_meta.get("max_items", 0)),
            "temperature": ocr_meta.get("temperature"),
            "top_p": ocr_meta.get("top_p"),
            "prompt_version_ocr": str(ocr_meta.get("prompt_version_ocr", "")),
        },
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
    parse_strategy = str(debug_meta.get("parse_strategy_used", ""))
    if reason == "ocr_tokens_empty":
        reasons = ["ocr_tokens_empty"]
    elif reason == "skipped" or reason:
        reasons = ["ocr_parse_failed"]
    else:
        reasons = ["ocr_tokens_empty"]
    if parse_strategy.startswith("array_bbox_only") or (isinstance(reason, str) and reason.startswith("array_bbox_only")):
        reasons.append("ocr_no_text_bbox_only")
    dedup_reasons: List[str] = []
    for item in reasons:
        if item not in dedup_reasons:
            dedup_reasons.append(item)
    reasons = dedup_reasons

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
