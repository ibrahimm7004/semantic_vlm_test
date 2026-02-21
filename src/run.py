import argparse
import json
import os
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*_args: Any, **_kwargs: Any) -> bool:
        return False

try:
    from .utils import (
        detect_friendli_mode,
        image_to_data_url,
        is_probable_endpoint_id,
        log,
        safe_json_parse,
    )
    from .pipeline_postprocess import (
        build_hard_abstain_result,
        compact_tokens_to_output_tokens,
        normalize_ocr_tokens_for_output,
        parse_ocr_output,
        sanitize_model_result,
        validate_and_enforce_grounding,
    )
except ImportError:
    from utils import detect_friendli_mode, image_to_data_url, is_probable_endpoint_id, log, safe_json_parse
    from pipeline_postprocess import (
        build_hard_abstain_result,
        compact_tokens_to_output_tokens,
        normalize_ocr_tokens_for_output,
        parse_ocr_output,
        sanitize_model_result,
        validate_and_enforce_grounding,
    )


OCR_PROMPT_TEMPLATE = (
    "Output OCR as JSONL only. One JSON object per line, no markdown, no commentary. "
    'Each line must be {{"t":"<token_text>","b":[x1,y1,x2,y2]}} with integer pixel coordinates. '
    "Return at most {max_items} tokens; prioritize numeric labels, entry/stop/targets, SL/TP, "
    "price levels, and annotated text near drawings; ignore repetitive axis tick labels and clutter. "
    "After the last JSONL object, output a single line exactly: __END__"
)


def build_ocr_prompt(max_items: int) -> str:
    return OCR_PROMPT_TEMPLATE.format(max_items=max_items)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Semantic VLM extractor for trading-chart images.")
    parser.add_argument("--image", required=True, help="Path to input image.")
    parser.add_argument(
        "--out",
        required=False,
        help="Path to output JSON. If omitted, writes next to image as <name>.result.json.",
    )
    parser.add_argument("--skip-ocr", action="store_true", help="Skip local OCR and use --ocr-json or empty OCR.")
    parser.add_argument(
        "--ocr-json",
        required=False,
        help="Path to existing ocr_tokens.json or raw OCR token array JSON file.",
    )
    parser.add_argument(
        "--verify-endpoint",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verify FRIENDLI_MODEL is reachable on FRIENDLI_BASE_URL before the main request.",
    )
    parser.add_argument(
        "--allow-vlm-without-ocr",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Allow VLM call even when OCR parsing failed or OCR token list is empty (research only).",
    )
    return parser.parse_args()


def resolve_output_path(image_path: Path, out_arg: str | None) -> Path:
    if out_arg:
        out_path = Path(out_arg)
        if out_path.suffix == "" or (out_path.exists() and out_path.is_dir()):
            return out_path / f"{image_path.stem}.result.json"
        return out_path
    return image_path.with_name(f"{image_path.stem}.result.json")


def build_ocr_result(
    model_id: str,
    tokens: List[Dict[str, Any]],
    prompt: str,
    raw_text: str = "",
    parse_error: str | None = None,
    parse_warning: str | None = None,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "model": model_id,
        "prompt": prompt,
        "tokens": tokens,
        "raw_text": raw_text,
        "error": parse_error,
    }
    if parse_warning:
        result["warning"] = parse_warning
    if parse_error and raw_text:
        result["raw_head"] = raw_text[:200]
        result["raw_tail"] = raw_text[-200:] if raw_text else ""
    return result


def load_ocr_json(ocr_json_path: Path, model_id: str, prompt: str, max_items: int) -> Dict[str, Any]:
    if not ocr_json_path.exists():
        raise FileNotFoundError(f"OCR JSON does not exist: {ocr_json_path}")

    raw_text = ocr_json_path.read_text(encoding="utf-8")
    parsed = safe_json_parse(raw_text)

    if isinstance(parsed, dict) and isinstance(parsed.get("tokens"), list):
        tokens, normalize_error = normalize_ocr_tokens_for_output(parsed["tokens"], max_items=max_items)
        parse_error = parsed.get("error")
        if normalize_error and not parse_error:
            parse_error = normalize_error
        result = build_ocr_result(
            model_id=model_id,
            tokens=tokens,
            prompt=prompt,
            raw_text=str(parsed.get("raw_text", raw_text)),
            parse_error=parse_error,
        )
        if "raw_head" in parsed:
            result["raw_head"] = parsed["raw_head"]
        if "raw_tail" in parsed:
            result["raw_tail"] = parsed["raw_tail"]
        return result

    tokens, parse_error = normalize_ocr_tokens_for_output(parsed, max_items=max_items)
    return build_ocr_result(
        model_id=model_id,
        tokens=tokens,
        prompt=prompt,
        raw_text=raw_text,
        parse_error=parse_error,
    )


def run_guten_ocr(image_path: Path, model_id: str, max_new_tokens: int, max_items: int) -> Dict[str, Any]:
    import torch
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    ocr_prompt = build_ocr_prompt(max_items=max_items)
    log(f"Loading OCR model: {model_id}")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        dtype="auto",
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(model_id, use_fast=False)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(image_path)},
                {"type": "text", "text": ocr_prompt},
            ],
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )

    if torch.cuda.is_available():
        inputs = inputs.to("cuda")

    if hasattr(model, "generation_config"):
        if hasattr(model.generation_config, "temperature"):
            model.generation_config.temperature = None
        if hasattr(model.generation_config, "top_p"):
            model.generation_config.top_p = None

    device_label = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"Running OCR generation on {device_label} (max_new_tokens={max_new_tokens})")
    started_at = time.time()
    generated_ids = model.generate(
        **inputs,
        do_sample=False,
        max_new_tokens=max_new_tokens,
    )
    elapsed = time.time() - started_at
    log(f"OCR generation completed in {elapsed:.1f}s")
    trimmed_ids = [
        output_ids[len(input_ids) :] for input_ids, output_ids in zip(inputs["input_ids"], generated_ids)
    ]
    raw_text = processor.batch_decode(
        trimmed_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    parse_meta = parse_ocr_output(raw_text=raw_text, max_items=max_items)
    compact_tokens = parse_meta["tokens"]
    tokens = compact_tokens_to_output_tokens(compact_tokens)
    parse_error = parse_meta["ocr_error"]
    parse_warning = "salvaged_partial_objects=true" if parse_meta.get("salvaged_partial") else None

    result = build_ocr_result(
        model_id=model_id,
        tokens=tokens,
        prompt=ocr_prompt,
        raw_text=raw_text,
        parse_error=parse_error,
        parse_warning=parse_warning,
    )
    if parse_error:
        log(f"OCR parse warning: {parse_error}", level="WARN")
    else:
        log(f"OCR parsed {len(tokens)} tokens")
    return result


def build_user_prompt(ocr_tokens: List[Dict[str, Any]], ocr_error: str | None) -> str:
    return (
        "Analyze the trading chart image and OCR evidence.\n"
        "Decide the intent category from exactly one of:\n"
        "trade_plan, levels_map, projection_path, pattern_callout, conditional_tree, "
        "event_reaction, unknown_low_quality.\n\n"
        "Rules:\n"
        "- Extract numeric outputs ONLY if grounded in OCR tokens.\n"
        '- If not grounded, use null values and explain why in "abstain_reasons".\n'
        "- Keep output deterministic and concise.\n\n"
        "Return a JSON object with fields:\n"
        "- intent: {label, confidence, evidence_keywords}\n"
        "- trade_plan: {side, entry, stop, targets[], confidence} or null\n"
        "- levels: {supports[], resistances[], zones[]}\n"
        "- projection: {direction, waypoints[], targets[]} or null\n"
        "- notes\n"
        '- abstain_reasons: []\n'
        "- debug: {used_ocr_token_count, model}\n\n"
        f"OCR_PARSE_ERROR: {ocr_error!r}\n"
        "OCR_TOKENS_JSON:\n"
        f"{json.dumps(ocr_tokens, ensure_ascii=False)}"
    )


def message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts)
    return str(content)


def call_friendli(
    token: str,
    base_url: str,
    model: str,
    max_tokens: int,
    image_data_url: str,
    user_prompt: str,
) -> Dict[str, Any]:
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=token)

    messages = [
        {
            "role": "system",
            "content": "You are a trading-chart analyst. Output MUST be valid JSON.",
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_prompt},
                {"type": "image_url", "image_url": {"url": image_data_url}},
            ],
        },
    ]

    request_kwargs = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
    }

    log("Calling Friendli chat.completions")
    try:
        response = client.chat.completions.create(
            **request_kwargs,
            response_format={"type": "json_object"},
        )
    except Exception as exc:
        error_text = str(exc).lower()
        if "response_format" in error_text or "json_object" in error_text:
            log("response_format=json_object unsupported, retrying without it", level="WARN")
            response = client.chat.completions.create(**request_kwargs)
        else:
            raise

    content = message_content_to_text(response.choices[0].message.content)
    parsed = safe_json_parse(content)
    if not isinstance(parsed, dict):
        raise ValueError("Friendli response was not valid JSON object.")
    return parsed


def _extract_openai_error(exc: Exception) -> tuple[int | None, str]:
    status = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    if status is None and response is not None:
        status = getattr(response, "status_code", None)
    message = str(exc).replace("\n", " ").strip()
    return status, message[:200]


def _is_timeout_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return "timeout" in text or "timed out" in text


def validate_friendli_config(base_url: str, model: str) -> str:
    mode = detect_friendli_mode(base_url)
    trimmed_base = base_url.rstrip("/")
    if not trimmed_base.endswith("/v1") or "/v1/v1" in trimmed_base:
        raise ValueError(
            "FRIENDLI_BASE_URL must be an OpenAI-compatible /v1 endpoint (example: "
            "https://api.friendli.ai/dedicated/v1)."
        )

    if mode == "dedicated" and "/" in model:
        raise ValueError(
            "Dedicated mode requires FRIENDLI_MODEL to be an endpoint id (for example depemikqp6eh783), "
            "not a model path."
        )
    if mode == "serverless" and is_probable_endpoint_id(model):
        raise ValueError(
            "Serverless mode expects a model name (for example Qwen/Qwen2.5-VL-7B-Instruct), "
            "not a dedicated endpoint id."
        )
    return mode


def verify_friendli_endpoint(token: str, base_url: str, model: str) -> None:
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=token)
    retry_delays = [0, 2, 4]
    last_status: int | None = None
    last_msg = ""

    for attempt, delay in enumerate(retry_delays):
        if delay:
            log(f"Endpoint may be sleeping/warming; retrying in {delay}s", level="WARN")
            time.sleep(delay)
        try:
            client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=5,
                temperature=0,
            )
            return
        except Exception as exc:
            status, msg = _extract_openai_error(exc)
            last_status, last_msg = status, msg
            if status == 404:
                raise ValueError(
                    "Endpoint id not found; update FRIENDLI_MODEL to the new endpoint id from Friendli UI."
                ) from exc
            is_warming = (status is not None and 500 <= status < 600) or _is_timeout_error(exc)
            if not is_warming or attempt == len(retry_delays) - 1:
                break

    if (last_status is not None and 500 <= last_status < 600) or ("timeout" in last_msg.lower()):
        raise RuntimeError("Endpoint may be sleeping/warming; retry or increase cooldown.")
    raise RuntimeError(f"Endpoint verification failed (status={last_status}): {last_msg}")


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> int:
    load_dotenv()
    args = parse_args()

    image_path = Path(args.image).expanduser().resolve()
    out_path = resolve_output_path(image_path, args.out)
    out_path = out_path.expanduser().resolve()
    ocr_out_path = out_path.with_name("ocr_tokens.json")

    friendli_token = os.getenv("FRIENDLI_TOKEN", "").strip()
    friendli_base_url = os.getenv("FRIENDLI_BASE_URL", "https://api.friendli.ai/dedicated/v1").strip()
    friendli_model = os.getenv("FRIENDLI_MODEL", "depemikqp6eh783").strip()
    ocr_model_id = os.getenv("OCR_MODEL_ID", "rootsautomation/GutenOCR-3B").strip()
    ocr_max_new_tokens = int(os.getenv("OCR_MAX_NEW_TOKENS", "4096"))
    ocr_max_items = int(os.getenv("OCR_MAX_ITEMS", "250"))
    max_tokens = int(os.getenv("MAX_TOKENS", "1500"))
    ocr_prompt = build_ocr_prompt(max_items=ocr_max_items)

    ocr_result: Dict[str, Any] = build_ocr_result(model_id=ocr_model_id, tokens=[], prompt=ocr_prompt)

    try:
        if not image_path.exists():
            raise FileNotFoundError(f"Image does not exist: {image_path}")

        friendli_mode = validate_friendli_config(friendli_base_url, friendli_model)
        log(f"Friendli config mode={friendli_mode} base_url={friendli_base_url} model={friendli_model}")

        if args.skip_ocr:
            if args.ocr_json:
                ocr_result = load_ocr_json(
                    Path(args.ocr_json).expanduser().resolve(),
                    model_id=ocr_model_id,
                    prompt=ocr_prompt,
                    max_items=ocr_max_items,
                )
            else:
                ocr_result = build_ocr_result(model_id=ocr_model_id, tokens=[], prompt=ocr_prompt, parse_error="skipped")
        else:
            import torch

            torch.manual_seed(0)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(0)
            ocr_result = run_guten_ocr(
                image_path=image_path,
                model_id=ocr_model_id,
                max_new_tokens=ocr_max_new_tokens,
                max_items=ocr_max_items,
            )
        write_json(ocr_out_path, ocr_result)
        log(f"Saved OCR intermediate: {ocr_out_path}")

        ocr_tokens = ocr_result.get("tokens", [])
        ocr_error = ocr_result.get("error")
        ocr_parse_ok = ocr_error is None and isinstance(ocr_tokens, list) and len(ocr_tokens) > 0

        if not ocr_parse_ok and not args.allow_vlm_without_ocr:
            analysis = build_hard_abstain_result(
                reason=ocr_error,
                debug_meta={"model": friendli_model},
            )
            final_payload = {
                "status": "ok",
                "image": str(image_path),
                "ocr_model": ocr_model_id,
                "friendli_model": friendli_model,
                "result": analysis,
            }
            write_json(out_path, final_payload)
            log(f"Saved final result (hard abstain): {out_path}")
            return 0

        if not friendli_token:
            raise ValueError("FRIENDLI_TOKEN is missing. Set it in .env.")
        if args.verify_endpoint:
            verify_friendli_endpoint(
                token=friendli_token,
                base_url=friendli_base_url,
                model=friendli_model,
            )

        prompt = build_user_prompt(ocr_tokens=ocr_result["tokens"], ocr_error=ocr_result.get("error"))
        image_data_url = image_to_data_url(image_path)

        analysis = call_friendli(
            token=friendli_token,
            base_url=friendli_base_url,
            model=friendli_model,
            max_tokens=max_tokens,
            image_data_url=image_data_url,
            user_prompt=prompt,
        )

        analysis = sanitize_model_result(analysis)
        debug = analysis.setdefault("debug", {})
        debug.setdefault("used_ocr_token_count", len(ocr_result.get("tokens", [])))
        debug.setdefault("model", friendli_model)
        debug["ocr_parse_ok"] = ocr_parse_ok
        if not ocr_parse_ok:
            debug["ocr_error"] = ocr_error
            if args.allow_vlm_without_ocr:
                debug["warning"] = "UNSAFE_NO_OCR_GROUNDING"
        analysis["debug"] = debug
        analysis, _validation_errors = validate_and_enforce_grounding(
            analysis,
            sent_ocr_tokens=ocr_result.get("tokens", []),
            ocr_parse_ok=ocr_parse_ok,
        )

        final_payload = {
            "status": "ok",
            "image": str(image_path),
            "ocr_model": ocr_model_id,
            "friendli_model": friendli_model,
            "result": analysis,
        }
        write_json(out_path, final_payload)
        log(f"Saved final result: {out_path}")
        return 0

    except Exception as exc:
        error_payload = {
            "status": "error",
            "image": str(image_path),
            "ocr_model": ocr_model_id,
            "friendli_model": friendli_model,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "ocr": ocr_result,
        }
        write_json(out_path, error_payload)
        write_json(ocr_out_path, ocr_result)
        log(f"Saved error result: {out_path}", level="ERROR")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
