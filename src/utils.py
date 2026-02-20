import base64
import json
import mimetypes
import re
from datetime import datetime
from pathlib import Path
from typing import Any


def log(message: str, level: str = "INFO") -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] [{level}] {message}")


def image_to_data_url(image_path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(image_path))
    mime = mime or "image/jpeg"
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def is_probable_endpoint_id(s: str) -> bool:
    candidate = (s or "").strip()
    if "/" in candidate:
        return False
    if not (8 <= len(candidate) <= 32):
        return False
    return bool(re.fullmatch(r"[A-Za-z0-9_-]+", candidate))


def detect_friendli_mode(base_url: str) -> str:
    lowered = (base_url or "").lower()
    if "/dedicated/" in lowered:
        return "dedicated"
    if "/serverless/" in lowered:
        return "serverless"
    return "unknown"


def extract_first_json_array(text: str) -> str | None:
    candidate = text.strip()
    if not candidate:
        return None

    fenced = re.search(r"```(?:json)?\s*(.*?)```", candidate, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        candidate = fenced.group(1).strip()

    start = candidate.find("[")
    if start < 0:
        return None

    depth = 0
    in_string = False
    escape = False

    for idx in range(start, len(candidate)):
        ch = candidate[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
            continue
        if ch == "[":
            depth += 1
            continue
        if ch == "]":
            depth -= 1
            if depth == 0:
                return candidate[start : idx + 1]

    return None


def safe_json_parse(text: Any) -> Any:
    if isinstance(text, (dict, list)):
        return text
    if not isinstance(text, str):
        return None

    candidate = text.strip()
    if not candidate:
        return None

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    fenced = re.search(r"```(?:json)?\s*(.*?)```", candidate, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        fenced_body = fenced.group(1).strip()
        try:
            return json.loads(fenced_body)
        except json.JSONDecodeError:
            pass

    first_array = extract_first_json_array(candidate)
    if first_array:
        try:
            return json.loads(first_array)
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    for i, ch in enumerate(candidate):
        if ch not in "{[":
            continue
        try:
            parsed, _ = decoder.raw_decode(candidate[i:])
            return parsed
        except json.JSONDecodeError:
            continue

    return None
