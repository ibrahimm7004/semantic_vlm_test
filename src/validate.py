from typing import Any, Dict, List, Tuple


def _as_nullable(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped == "" or stripped.lower() == "null":
            return None
    return value


def _as_float(value: Any) -> float | None:
    value = _as_nullable(value)
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        compact = value.strip().replace(",", "")
        if compact.startswith("$"):
            compact = compact[1:]
        try:
            return float(compact)
        except ValueError:
            return None
    return None


def _string_list(value: Any) -> List[str]:
    if not isinstance(value, list):
        return []
    return [str(v) for v in value]


def _float_list(value: Any) -> List[float]:
    if not isinstance(value, list):
        return []
    out: List[float] = []
    for item in value:
        numeric = _as_float(item)
        if numeric is not None:
            out.append(numeric)
    return out


def _normalize_int_count(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.lstrip("-").isdigit():
            return int(stripped)
    return default


def _dedup_keep_order(values: List[str]) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def normalize_and_validate_result(obj: dict) -> Tuple[dict, List[str]]:
    validation_errors: List[str] = []
    source = obj if isinstance(obj, dict) else {}

    raw_intent = source.get("intent")
    intent_label = "unknown_low_quality"
    intent_confidence = 0.0
    intent_evidence_keywords: List[str] = []
    if isinstance(raw_intent, dict):
        label_raw = raw_intent.get("label")
        if isinstance(label_raw, str) and label_raw.strip():
            intent_label = label_raw.strip()
        conf_raw = _as_float(raw_intent.get("confidence"))
        if conf_raw is not None:
            intent_confidence = conf_raw
        intent_evidence_keywords = _string_list(raw_intent.get("evidence_keywords"))

    raw_trade_plan = _as_nullable(source.get("trade_plan"))
    trade_plan: Dict[str, Any] | None = None
    if isinstance(raw_trade_plan, dict):
        side_raw = _as_nullable(raw_trade_plan.get("side"))
        side: str | None = None
        if isinstance(side_raw, str):
            lowered = side_raw.strip().lower()
            if lowered in {"buy", "long"}:
                side = "buy"
            elif lowered in {"sell", "short"}:
                side = "sell"
            elif lowered:
                validation_errors.append("trade_plan_side_invalid")
        trade_plan = {
            "side": side,
            "entry": _as_float(raw_trade_plan.get("entry")),
            "stop": _as_float(raw_trade_plan.get("stop")),
            "targets": _float_list(raw_trade_plan.get("targets")),
            "confidence": _as_float(raw_trade_plan.get("confidence")),
        }

    raw_levels = source.get("levels")
    levels_supports: List[float] = []
    levels_resistances: List[float] = []
    levels_zones: List[dict | float] = []
    if isinstance(raw_levels, dict):
        levels_supports = _float_list(raw_levels.get("supports"))
        levels_resistances = _float_list(raw_levels.get("resistances"))
        raw_zones = raw_levels.get("zones")
        if isinstance(raw_zones, list):
            for zone in raw_zones:
                if isinstance(zone, dict):
                    levels_zones.append(zone)
                    continue
                numeric_zone = _as_float(zone)
                if numeric_zone is not None:
                    levels_zones.append(numeric_zone)

    raw_projection = _as_nullable(source.get("projection"))
    projection: Dict[str, Any] | None = None
    if isinstance(raw_projection, dict):
        direction_raw = _as_nullable(raw_projection.get("direction"))
        direction: str | None = None
        if isinstance(direction_raw, str):
            lowered = direction_raw.strip().lower()
            if lowered in {"up", "down"}:
                direction = lowered
            elif lowered:
                validation_errors.append("projection_direction_invalid")
        projection = {
            "direction": direction,
            "waypoints": _float_list(raw_projection.get("waypoints")),
            "targets": _float_list(raw_projection.get("targets")),
        }

    notes_value = source.get("notes", "")
    notes = notes_value if isinstance(notes_value, str) else str(notes_value)

    abstain_reasons = _string_list(source.get("abstain_reasons"))
    debug = source.get("debug")
    debug = debug.copy() if isinstance(debug, dict) else {}

    debug["sent_ocr_token_count"] = _normalize_int_count(debug.get("sent_ocr_token_count"), 0)
    debug["used_ocr_token_count"] = _normalize_int_count(
        debug.get("used_ocr_token_count"),
        debug["sent_ocr_token_count"],
    )
    if not isinstance(debug.get("ocr_parse_ok"), bool):
        debug["ocr_parse_ok"] = False
    debug["ocr_error"] = _as_nullable(debug.get("ocr_error"))
    debug["validation_errors"] = _string_list(debug.get("validation_errors"))

    if trade_plan is not None:
        side = trade_plan.get("side")
        entry = trade_plan.get("entry")
        stop = trade_plan.get("stop")
        targets = trade_plan.get("targets", [])
        inconsistent = False
        if side == "buy" and entry is not None and stop is not None:
            if not stop < entry:
                inconsistent = True
            if targets and not all(target > entry for target in targets):
                inconsistent = True
        if side == "sell" and entry is not None and stop is not None:
            if not stop > entry:
                inconsistent = True
            if targets and not all(target < entry for target in targets):
                inconsistent = True
        if inconsistent:
            trade_plan = None
            validation_errors.append("trade_plan_inconsistent")
            abstain_reasons.append("trade_plan_inconsistent")

    sent_count = debug["sent_ocr_token_count"]
    used_count = debug["used_ocr_token_count"]
    if sent_count == 0 or used_count == 0:
        trade_plan = None
        projection = None
        levels_supports = []
        levels_resistances = []
        levels_zones = []
        abstain_reasons.append("no_ocr_grounding")

    abstain_reasons = _dedup_keep_order(abstain_reasons)
    validation_errors = _dedup_keep_order(validation_errors)
    debug["validation_errors"] = _dedup_keep_order(debug["validation_errors"] + validation_errors)

    normalized = {
        "intent": {
            "label": str(intent_label),
            "confidence": float(intent_confidence),
            "evidence_keywords": intent_evidence_keywords,
        },
        "trade_plan": trade_plan,
        "levels": {
            "supports": levels_supports,
            "resistances": levels_resistances,
            "zones": levels_zones,
        },
        "projection": projection,
        "notes": notes,
        "abstain_reasons": abstain_reasons,
        "debug": debug,
    }

    return normalized, validation_errors
