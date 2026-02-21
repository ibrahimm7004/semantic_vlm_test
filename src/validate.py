import re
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


def normalize_num_str(s: str) -> str:
    candidate = str(s or "").strip().lower()
    candidate = candidate.replace(",", "")
    candidate = candidate.replace("$", "")
    candidate = candidate.replace("\u2212", "-")
    return candidate


def parse_float_safe(x: Any) -> float | None:
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        normalized = normalize_num_str(x)
        if normalized in {"", "-", ".", "-."}:
            return None
        try:
            return float(normalized)
        except ValueError:
            return None
    return None


def canonicalize_ocr_tokens(ocr_tokens: Any) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    if not isinstance(ocr_tokens, list):
        return normalized
    for token in ocr_tokens:
        if isinstance(token, str):
            text = token.strip()
            if text:
                normalized.append({"t": text, "b": None})
            continue
        if not isinstance(token, dict):
            continue
        text_value = token.get("t", token.get("text", ""))
        text = str(text_value).strip()
        if not text:
            continue
        bbox = token.get("b", token.get("bbox"))
        normalized.append({"t": text, "b": bbox})
    return normalized


def token_text_index(ocr_tokens: Any) -> Dict[str, Any]:
    canonical = canonicalize_ocr_tokens(ocr_tokens)
    counts: Dict[str, int] = {}
    normalized_texts: set[str] = set()
    numeric_like: set[str] = set()
    token_records: List[Dict[str, Any]] = []

    for idx, token in enumerate(canonical):
        original = str(token.get("t", ""))
        norm = normalize_num_str(original)
        counts[norm] = counts.get(norm, 0) + 1
        normalized_texts.add(norm)
        numeric_value = parse_float_safe(original)
        if numeric_value is not None:
            numeric_like.add(norm)
        token_records.append(
            {
                "idx": idx,
                "original": original,
                "normalized": norm,
                "numeric_float": numeric_value,
            }
        )

    return {
        "canonical_tokens": canonical,
        "normalized_set": normalized_texts,
        "numeric_like_set": numeric_like,
        "counts": counts,
        "records": token_records,
    }


def _compact_float_str(value: float) -> str:
    if value.is_integer():
        return str(int(value))
    text = f"{value:.12f}".rstrip("0").rstrip(".")
    return text or "0"


def _numeric_variants(value: float, raw_value: Any = None) -> List[str]:
    variants: List[str] = []
    if isinstance(raw_value, str):
        normalized_raw = normalize_num_str(raw_value)
        if normalized_raw:
            variants.append(normalized_raw)
    compact = normalize_num_str(_compact_float_str(value))
    if compact:
        variants.append(compact)
    scientific = normalize_num_str(f"{value}")
    if scientific:
        variants.append(scientific)
    out: List[str] = []
    seen: set[str] = set()
    for variant in variants:
        if variant not in seen:
            seen.add(variant)
            out.append(variant)
    return out


def _contains_numeric_variant(token_norm: str, variant: str) -> bool:
    if token_norm == variant:
        return True
    pattern = rf"(?<![\d.]){re.escape(variant)}(?![\d.])"
    return re.search(pattern, token_norm) is not None


def _match_numeric_value(
    value_float: float,
    *,
    raw_value: Any,
    token_records: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    variants = _numeric_variants(value_float, raw_value=raw_value)
    matched: List[Dict[str, Any]] = []
    for record in token_records:
        token_norm = str(record["normalized"])
        token_float = record.get("numeric_float")
        hit = False
        for variant in variants:
            if _contains_numeric_variant(token_norm, variant):
                hit = True
                break
        if not hit and token_float is not None:
            if abs(float(token_float) - value_float) <= 1e-6:
                hit = True
        if hit:
            matched.append(record)
    return matched


def _ensure_debug(obj: Dict[str, Any]) -> Dict[str, Any]:
    debug = obj.get("debug")
    if not isinstance(debug, dict):
        debug = {}
        obj["debug"] = debug
    return debug


def _ensure_abstain(obj: Dict[str, Any]) -> List[str]:
    abstain = obj.get("abstain_reasons")
    if not isinstance(abstain, list):
        abstain = []
        obj["abstain_reasons"] = abstain
    return abstain


def enforce_numeric_grounding(
    obj: Dict[str, Any],
    ocr_tokens: Any,
    ocr_parse_ok: bool,
    sent_ocr_token_count: int,
) -> Tuple[Dict[str, Any], List[str]]:
    validation_errors: List[str] = []
    debug = _ensure_debug(obj)
    abstain_reasons = _ensure_abstain(obj)

    token_index = token_text_index(ocr_tokens)
    token_records = token_index["records"]
    canonical_tokens = token_index["canonical_tokens"]
    sent_count = int(sent_ocr_token_count) if isinstance(sent_ocr_token_count, int) else len(canonical_tokens)
    if sent_count < 0:
        sent_count = 0

    debug["sent_ocr_token_count"] = sent_count
    debug["grounding_matches"] = {}
    debug["ungrounded_numeric_attempts_count"] = 0

    if (not ocr_parse_ok) or sent_count == 0:
        debug["used_ocr_token_count"] = 0
        return obj, validation_errors

    # Bbox-only OCR payloads may have sent tokens but no text evidence.
    if not token_records:
        obj["trade_plan"] = None
        obj["projection"] = None
        obj["levels"] = {"supports": [], "resistances": [], "zones": []}
        if "no_ocr_grounding" not in abstain_reasons:
            abstain_reasons.append("no_ocr_grounding")
        debug["used_ocr_token_count"] = 0
        obj["abstain_reasons"] = _dedup_keep_order([str(x) for x in abstain_reasons])
        return obj, validation_errors

    matched_token_indices: set[int] = set()
    grounding_matches: Dict[str, List[str]] = {}
    ungrounded_attempts = 0
    levels_has_ungrounded = False

    def match_value(path: str, value: Any) -> bool:
        nonlocal ungrounded_attempts
        numeric = parse_float_safe(value)
        if numeric is None:
            return True
        matches = _match_numeric_value(numeric, raw_value=value, token_records=token_records)
        if not matches:
            ungrounded_attempts += 1
            return False
        matched_texts = [str(m["original"]) for m in matches]
        for m in matches:
            matched_token_indices.add(int(m["idx"]))
        if len(grounding_matches) < 30:
            grounding_matches[path] = matched_texts[:5]
        return True

    trade_plan = obj.get("trade_plan")
    if isinstance(trade_plan, dict):
        trade_ok = True
        if not match_value("trade_plan.entry", trade_plan.get("entry")):
            trade_ok = False
        if not match_value("trade_plan.stop", trade_plan.get("stop")):
            trade_ok = False
        targets = trade_plan.get("targets")
        if isinstance(targets, list):
            for idx, target in enumerate(targets):
                if not match_value(f"trade_plan.targets[{idx}]", target):
                    trade_ok = False
        if not trade_ok:
            obj["trade_plan"] = None
            abstain_reasons.append("not_ocr_grounded:trade_plan")
            validation_errors.append("not_ocr_grounded:trade_plan")

    projection = obj.get("projection")
    if isinstance(projection, dict):
        projection_ok = True
        waypoints = projection.get("waypoints")
        if isinstance(waypoints, list):
            for idx, waypoint in enumerate(waypoints):
                if not match_value(f"projection.waypoints[{idx}]", waypoint):
                    projection_ok = False
        targets = projection.get("targets")
        if isinstance(targets, list):
            for idx, target in enumerate(targets):
                if not match_value(f"projection.targets[{idx}]", target):
                    projection_ok = False
        if not projection_ok:
            obj["projection"] = None
            abstain_reasons.append("not_ocr_grounded:projection")
            validation_errors.append("not_ocr_grounded:projection")

    levels = obj.get("levels")
    if not isinstance(levels, dict):
        levels = {}

    def filter_numeric_list(values: Any, path_prefix: str) -> List[Any]:
        nonlocal levels_has_ungrounded
        kept: List[Any] = []
        if not isinstance(values, list):
            return kept
        for idx, value in enumerate(values):
            if match_value(f"{path_prefix}[{idx}]", value):
                kept.append(value)
            else:
                levels_has_ungrounded = True
        return kept

    levels["supports"] = filter_numeric_list(levels.get("supports"), "levels.supports")
    levels["resistances"] = filter_numeric_list(levels.get("resistances"), "levels.resistances")

    zones = levels.get("zones")
    kept_zones: List[Any] = []
    if isinstance(zones, list):
        for idx, zone in enumerate(zones):
            if isinstance(zone, dict):
                new_zone: Dict[str, Any] = {}
                for key, value in zone.items():
                    numeric = parse_float_safe(value)
                    if numeric is None:
                        new_zone[key] = value
                        continue
                    if match_value(f"levels.zones[{idx}].{key}", value):
                        new_zone[key] = value
                    else:
                        levels_has_ungrounded = True
                if new_zone:
                    kept_zones.append(new_zone)
            else:
                if match_value(f"levels.zones[{idx}]", zone):
                    kept_zones.append(zone)
                else:
                    levels_has_ungrounded = True
    levels["zones"] = kept_zones
    obj["levels"] = levels

    if levels_has_ungrounded:
        abstain_reasons.append("not_ocr_grounded:levels")
        validation_errors.append("not_ocr_grounded:levels")

    used_count = min(sent_count, len(matched_token_indices))
    debug["used_ocr_token_count"] = used_count
    debug["grounding_matches"] = grounding_matches
    debug["ungrounded_numeric_attempts_count"] = ungrounded_attempts

    obj["abstain_reasons"] = _dedup_keep_order([str(x) for x in abstain_reasons])
    validation_errors = _dedup_keep_order(validation_errors)
    return obj, validation_errors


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

    sent_count = _normalize_int_count(debug.get("sent_ocr_token_count"), 0)
    used_count = _normalize_int_count(
        debug.get("used_ocr_token_count"),
        sent_count,
    )
    if sent_count < 0:
        sent_count = 0
    if used_count < 0:
        used_count = 0
    if used_count > sent_count:
        used_count = sent_count
    debug["sent_ocr_token_count"] = sent_count
    debug["used_ocr_token_count"] = used_count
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
