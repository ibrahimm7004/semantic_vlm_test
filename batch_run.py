import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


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


def main() -> int:
    args = parse_args()

    root = Path.cwd()
    images_dir = (root / args.images_dir).resolve()
    out_dir = (root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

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

        item = {
            "index": idx,
            "image": str(image_path),
            "output_dir": str(image_out_dir),
            "result_json": str(result_path),
            "ocr_json": str(image_out_dir / "ocr_tokens.json"),
            "exit_code": completed.returncode,
            "status": status,
        }
        results.append(item)

        if completed.returncode != 0 and args.stop_on_error:
            break

    ok_count = sum(1 for r in results if r["exit_code"] == 0)
    fail_count = len(results) - ok_count
    summary = {
        "images_dir": str(images_dir),
        "out_dir": str(out_dir),
        "total": len(results),
        "ok": ok_count,
        "failed": fail_count,
        "items": results,
    }
    summary_path = out_dir / "batch_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Done: total={len(results)} ok={ok_count} failed={fail_count}")
    print(f"Summary: {summary_path}")
    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
