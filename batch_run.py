import argparse
from datetime import datetime, timezone
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from src.preflight import get_env_report


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def slugify(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "image"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run src/run.py across all images in a folder.")
    parser.add_argument("--images-dir", default="test-images", help="Folder containing images.")
    parser.add_argument("--out-dir", default="out", help="Parent output folder for per-image subfolders.")
    parser.add_argument("--skip-ocr", action="store_true", help="Pass --skip-ocr to src/run.py.")
    parser.add_argument(
        "--verify-endpoint",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pass --verify-endpoint/--no-verify-endpoint to src/run.py.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional max number of images to process.")
    parser.add_argument("--stop-on-error", action="store_true", help="Stop at first failed image run.")
    return parser.parse_args()


def list_images(images_dir: Path) -> list[Path]:
    images = [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
    images.sort(key=lambda p: p.name.lower())
    return images


def read_result_status(result_path: Path) -> str:
    if not result_path.exists():
        return "missing_result"
    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        return str(payload.get("status", "unknown"))
    except Exception:
        return "invalid_json"


def _to_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.lstrip("-").isdigit():
            return int(stripped)
    return default


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = max(1, int(math.ceil((q / 100.0) * len(ordered))))
    rank = min(rank, len(ordered))
    return float(ordered[rank - 1])


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _extract_result_metrics(result_path: Path) -> dict[str, Any]:
    default = {
        "status": "missing_result",
        "ocr_parse_ok": False,
        "sent_ocr_token_count": 0,
        "used_ocr_token_count": 0,
        "ungrounded_numeric_attempts_count": 0,
        "abstain_reasons": [],
        "intent_label": "",
        "validation_errors": ["missing_result"],
        "trade_plan_present": False,
    }
    if not result_path.exists():
        return default

    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    except Exception:
        invalid = dict(default)
        invalid["status"] = "invalid_json"
        invalid["validation_errors"] = ["invalid_json"]
        return invalid

    result = payload.get("result") if isinstance(payload, dict) else {}
    result = result if isinstance(result, dict) else {}
    debug = result.get("debug") if isinstance(result.get("debug"), dict) else {}

    abstain_reasons = result.get("abstain_reasons")
    if not isinstance(abstain_reasons, list):
        abstain_reasons = []
    abstain_reasons = [str(x) for x in abstain_reasons]

    validation_errors = debug.get("validation_errors")
    if not isinstance(validation_errors, list):
        validation_errors = []
    validation_errors = [str(x) for x in validation_errors]

    intent = result.get("intent") if isinstance(result.get("intent"), dict) else {}
    intent_label = str(intent.get("label", "")) if intent else ""
    trade_plan_present = isinstance(result.get("trade_plan"), dict)

    return {
        "status": str(payload.get("status", "unknown")) if isinstance(payload, dict) else "unknown",
        "ocr_parse_ok": bool(debug.get("ocr_parse_ok", False)),
        "sent_ocr_token_count": _to_int(debug.get("sent_ocr_token_count"), 0),
        "used_ocr_token_count": _to_int(debug.get("used_ocr_token_count"), 0),
        "ungrounded_numeric_attempts_count": _to_int(debug.get("ungrounded_numeric_attempts_count"), 0),
        "abstain_reasons": abstain_reasons,
        "intent_label": intent_label,
        "validation_errors": validation_errors,
        "trade_plan_present": trade_plan_present,
    }


def _extract_ocr_metrics(ocr_path: Path) -> dict[str, Any]:
    default = {
        "parse_strategy_used": "fail",
        "ended_with_sentinel": False,
        "salvaged_partial": False,
        "token_count_numeric_like": 0,
    }
    if not ocr_path.exists():
        return default
    try:
        payload = json.loads(ocr_path.read_text(encoding="utf-8"))
    except Exception:
        return default
    if not isinstance(payload, dict):
        return default
    return {
        "parse_strategy_used": str(payload.get("parse_strategy_used", "fail")),
        "ended_with_sentinel": bool(payload.get("ended_with_sentinel", False)),
        "salvaged_partial": bool(payload.get("salvaged_partial", False)),
        "token_count_numeric_like": _to_int(payload.get("token_count_numeric_like"), 0),
    }


def _build_quality_metrics(items: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(items)
    if n == 0:
        return {
            "ocr_parse_ok_rate": 0.0,
            "nonempty_token_rate": 0.0,
            "jsonl_sentinel_rate": 0.0,
            "salvage_rate": 0.0,
            "parse_strategy_counts": {},
            "sent_ocr_token_count_stats": {"mean": 0.0, "p50": 0.0, "p90": 0.0},
            "used_ocr_token_count_stats": {"mean": 0.0, "p50": 0.0, "p90": 0.0},
            "token_count_numeric_like_stats": {"mean": 0.0, "p50": 0.0, "p90": 0.0},
            "abstain_rate": 0.0,
            "schema_valid_rate": 0.0,
            "trade_plan_consistency_rate": 0.0,
            "abstain_reason_counts": {},
        }

    sent_counts = [float(item["sent_ocr_token_count"]) for item in items]
    used_counts = [float(item["used_ocr_token_count"]) for item in items]
    ungrounded_attempts = sum(int(item.get("ungrounded_numeric_attempts_count", 0)) for item in items)
    numeric_like_counts = [float(item.get("token_count_numeric_like", 0)) for item in items]
    ocr_ok = sum(1 for item in items if item["ocr_parse_ok"])
    nonempty = sum(1 for item in items if item["sent_ocr_token_count"] > 0)
    sentinel_hits = sum(1 for item in items if item.get("ended_with_sentinel"))
    salvage_hits = sum(1 for item in items if item.get("parse_strategy_used") == "salvage" or item.get("salvaged_partial"))
    abstain = sum(
        1
        for item in items
        if item["abstain_reasons"] or item["intent_label"] == "unknown_low_quality"
    )
    schema_valid = sum(1 for item in items if not item["validation_errors"])
    trade_consistent = sum(
        1
        for item in items
        if item["trade_plan_present"]
        and "trade_plan_inconsistent" not in item["validation_errors"]
        and "trade_plan_inconsistent" not in item["abstain_reasons"]
    )

    abstain_reason_counts: dict[str, int] = {}
    for item in items:
        for reason in item["abstain_reasons"]:
            abstain_reason_counts[reason] = abstain_reason_counts.get(reason, 0) + 1
    abstain_reason_counts = dict(
        sorted(abstain_reason_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    )
    parse_strategy_counts: dict[str, int] = {}
    for item in items:
        strategy = str(item.get("parse_strategy_used", "fail"))
        parse_strategy_counts[strategy] = parse_strategy_counts.get(strategy, 0) + 1
    parse_strategy_counts = dict(sorted(parse_strategy_counts.items(), key=lambda kv: kv[0]))

    return {
        "ocr_parse_ok_rate": ocr_ok / n,
        "nonempty_token_rate": nonempty / n,
        "jsonl_sentinel_rate": sentinel_hits / n,
        "salvage_rate": salvage_hits / n,
        "parse_strategy_counts": parse_strategy_counts,
        "sent_ocr_token_count_stats": {
            "mean": _mean(sent_counts),
            "p50": _percentile(sent_counts, 50),
            "p90": _percentile(sent_counts, 90),
        },
        "used_ocr_token_count_stats": {
            "mean": _mean(used_counts),
            "p50": _percentile(used_counts, 50),
            "p90": _percentile(used_counts, 90),
        },
        "ungrounded_numeric_attempts_count": int(ungrounded_attempts),
        "token_count_numeric_like_stats": {
            "mean": _mean(numeric_like_counts),
            "p50": _percentile(numeric_like_counts, 50),
            "p90": _percentile(numeric_like_counts, 90),
        },
        "abstain_rate": abstain / n,
        "schema_valid_rate": schema_valid / n,
        "trade_plan_consistency_rate": trade_consistent / n,
        "abstain_reason_counts": abstain_reason_counts,
    }


def _write_batch_env_artifact(out_dir: Path) -> None:
    repo_version = None
    try:
        repo_version = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(Path.cwd()),
            text=True,
        ).strip() or None
    except Exception:
        repo_version = None

    payload = get_env_report()
    payload["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    payload["repo_version"] = repo_version
    payload["prompt_version_vlm"] = os.getenv("PROMPT_VERSION_VLM", "vlm_prompt_v1")
    payload["prompt_version_ocr"] = os.getenv("PROMPT_VERSION_OCR", "ocr_prompt_v1")
    payload["friendli_base_url"] = os.getenv("FRIENDLI_BASE_URL", "https://api.friendli.ai/dedicated/v1")
    payload["friendli_model"] = os.getenv("FRIENDLI_MODEL", "depemikqp6eh783")
    (out_dir / "env.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def main() -> int:
    args = parse_args()

    root = Path.cwd()
    images_dir = (root / args.images_dir).resolve()
    out_dir = (root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_batch_env_artifact(out_dir)

    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    images = list_images(images_dir)
    if args.limit and args.limit > 0:
        images = images[: args.limit]
    if not images:
        raise ValueError(f"No supported image files found in {images_dir}")

    results: list[dict[str, Any]] = []
    python_exe = sys.executable

    total = len(images)
    for idx, image_path in enumerate(images, start=1):
        folder_name = f"{idx:02d}_{slugify(image_path.stem)}"
        image_out_dir = out_dir / folder_name
        image_out_dir.mkdir(parents=True, exist_ok=True)
        result_path = image_out_dir / "result.json"

        cmd = [python_exe, "src/run.py", "--image", str(image_path), "--out", str(result_path)]
        if args.skip_ocr:
            cmd.append("--skip-ocr")
        if args.verify_endpoint:
            cmd.append("--verify-endpoint")
        else:
            cmd.append("--no-verify-endpoint")

        print(f"[{idx}/{total}] {image_path.name} -> {image_out_dir}")
        completed = subprocess.run(cmd, cwd=str(root))
        status = read_result_status(result_path)
        extracted = _extract_result_metrics(result_path)
        ocr_path = image_out_dir / "ocr_tokens.json"
        ocr_metrics = _extract_ocr_metrics(ocr_path)

        item = {
            "index": idx,
            "image": str(image_path),
            "output_dir": str(image_out_dir),
            "result_json": str(result_path),
            "ocr_json": str(ocr_path),
            "exit_code": completed.returncode,
            "status": status,
            "ocr_parse_ok": extracted["ocr_parse_ok"],
            "sent_ocr_token_count": extracted["sent_ocr_token_count"],
            "used_ocr_token_count": extracted["used_ocr_token_count"],
            "ungrounded_numeric_attempts_count": extracted["ungrounded_numeric_attempts_count"],
            "parse_strategy_used": ocr_metrics["parse_strategy_used"],
            "ended_with_sentinel": ocr_metrics["ended_with_sentinel"],
            "salvaged_partial": ocr_metrics["salvaged_partial"],
            "token_count_numeric_like": ocr_metrics["token_count_numeric_like"],
            "abstain_reasons": extracted["abstain_reasons"],
            "intent_label": extracted["intent_label"],
            "validation_errors": extracted["validation_errors"],
            "trade_plan_present": extracted["trade_plan_present"],
        }
        results.append(item)

        if completed.returncode != 0 and args.stop_on_error:
            break

    ok_count = sum(1 for r in results if r["exit_code"] == 0)
    fail_count = len(results) - ok_count
    ok_items = [r for r in results if r["status"] == "ok"]
    missing_result_count = sum(1 for r in results if r["status"] == "missing_result")
    invalid_json_count = sum(1 for r in results if r["status"] == "invalid_json")

    summary = {
        "images_dir": str(images_dir),
        "out_dir": str(out_dir),
        "total": len(results),
        "ok": ok_count,
        "failed": fail_count,
        "run_health": {
            "total": len(results),
            "ok": ok_count,
            "failed": fail_count,
            "ok_rate": (ok_count / len(results)) if results else 0.0,
            "missing_result_count": missing_result_count,
            "invalid_json_count": invalid_json_count,
        },
        "quality": _build_quality_metrics(ok_items),
        "items": results,
    }
    summary_path = out_dir / "batch_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    print(f"Done: total={len(results)} ok={ok_count} failed={fail_count}")
    print(f"Summary: {summary_path}")
    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
