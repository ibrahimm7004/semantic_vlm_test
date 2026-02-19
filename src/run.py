import argparse
import json
import os
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

import torch
from dotenv import load_dotenv
from openai import OpenAI
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

try:
    from .utils import image_to_data_url, log, safe_json_parse
except ImportError:
    from utils import image_to_data_url, log, safe_json_parse


OCR_PROMPT = (
    'Return OCR as a JSON array of objects with keys "text" and "bbox" '
    'where bbox is [x1,y1,x2,y2] in pixel coords.'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Semantic VLM extractor for trading-chart images.")
    parser.add_argument("--image", required=True, help="Path to input image.")
    parser.add_argument(
        "--out",
        required=False,
        help="Path to output JSON. If omitted, writes next to image as <name>.result.json.",
    )
    return parser.parse_args()


def resolve_output_path(image_path: Path, out_arg: str | None) -> Path:
    if out_arg:
        out_path = Path(out_arg)
        if out_path.suffix == "" or (out_path.exists() and out_path.is_dir()):
            return out_path / f"{image_path.stem}.result.json"
        return out_path
    return image_path.with_name(f"{image_path.stem}.result.json")


def normalize_ocr_tokens(parsed: Any) -> tuple[List[Dict[str, Any]], str | None]:
    if not isinstance(parsed, list):
        return [], "OCR output was not a JSON array."

    tokens: List[Dict[str, Any]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        bbox = item.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue
        try:
            bbox_nums = [int(round(float(v))) for v in bbox]
        except (TypeError, ValueError):
            continue
        tokens.append({"text": text, "bbox": bbox_nums})
    return tokens, None


def run_guten_ocr(image_path: Path, model_id: str, max_new_tokens: int) -> Dict[str, Any]:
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
                {"type": "text", "text": OCR_PROMPT},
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

    parsed = safe_json_parse(raw_text)
    tokens, parse_error = normalize_ocr_tokens(parsed)

    result: Dict[str, Any] = {
        "model": model_id,
        "prompt": OCR_PROMPT,
        "tokens": tokens,
        "raw_text": raw_text,
        "error": parse_error,
    }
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
    friendli_base_url = os.getenv("FRIENDLI_BASE_URL", "https://api.friendli.ai/serverless/v1").strip()
    friendli_model = os.getenv("FRIENDLI_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct").strip()
    ocr_model_id = os.getenv("OCR_MODEL_ID", "rootsautomation/GutenOCR-3B").strip()
    ocr_max_new_tokens = int(os.getenv("OCR_MAX_NEW_TOKENS", "256"))
    max_tokens = int(os.getenv("MAX_TOKENS", "1500"))

    ocr_result: Dict[str, Any] = {"tokens": [], "error": None, "raw_text": "", "model": ocr_model_id}

    try:
        if not image_path.exists():
            raise FileNotFoundError(f"Image does not exist: {image_path}")
        if not friendli_token:
            raise ValueError("FRIENDLI_TOKEN is missing. Set it in .env.")

        torch.manual_seed(0)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(0)

        ocr_result = run_guten_ocr(
            image_path=image_path,
            model_id=ocr_model_id,
            max_new_tokens=ocr_max_new_tokens,
        )
        write_json(ocr_out_path, ocr_result)
        log(f"Saved OCR intermediate: {ocr_out_path}")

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

        debug = analysis.get("debug")
        if not isinstance(debug, dict):
            debug = {}
        debug.setdefault("used_ocr_token_count", len(ocr_result.get("tokens", [])))
        debug.setdefault("model", friendli_model)
        analysis["debug"] = debug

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
