# semantic_vlm_test

Local OCR + semantic extraction pipeline for trading-chart images.

## What it does

1. Runs GutenOCR locally (`rootsautomation/GutenOCR-3B`) to get OCR tokens with bounding boxes.
2. Sends the original image (as base64 data URL) and OCR JSON to Qwen via Friendli OpenAI-compatible API.
3. Saves:
   - final result JSON to `--out` (or next to image if omitted)
   - intermediate OCR output to `ocr_tokens.json` beside the output file

## Quickstart (Windows, Python 3.10+)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Use a dedicated virtual environment for this project. Installing into global Python can conflict with existing `torch`/`torchvision` packages from other repos.

Edit `.env` and set `FRIENDLI_TOKEN` (copy from `.env.example`), then run:

```powershell
python src/run.py --image path\to\img.jpg --out out\result.json
```

`--out` can be a JSON file path (for example `out\result.json`) or a folder (for example `out\`).

## Vast.ai GPU

For host-python + venv setup on Vast.ai, see `REMOTE.md`.

## Environment variables

- `FRIENDLI_TOKEN` (required)
- `FRIENDLI_BASE_URL` (default: `https://api.friendli.ai/serverless/v1`)
- `FRIENDLI_MODEL` (default: `Qwen/Qwen2.5-VL-7B-Instruct`)
- `OCR_MODEL_ID` (default: `rootsautomation/GutenOCR-3B`)
- `OCR_MAX_NEW_TOKENS` (default: `256`) for local OCR generation length/speed
- `MAX_TOKENS` (default: `1500`)

## Troubleshooting

- If you see `RuntimeError: operator torchvision::nms does not exist`, your `torch` and `torchvision` versions are mismatched.
- Recreate a clean venv and reinstall from `requirements.txt`.
- If you see `A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x`, install `numpy<2` in the venv and reinstall requirements.
- If you see an error that `device_map="auto"` requires `accelerate`, install dependencies again (or run `pip install accelerate`).
