# semantic_vlm_test

Local OCR + semantic extraction pipeline for trading-chart images.

## What it does

1. Runs GutenOCR locally (`rootsautomation/GutenOCR-3B`) to get OCR tokens with bounding boxes.
   - OCR prompt requests truncation-resistant JSONL (`{"t": "...", "b": [x1,y1,x2,y2]}` per line) terminated by `__END__`.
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

## Diagnostics

```powershell
python friendli_probe.py
pytest -q
python src/run.py --skip-ocr --image "chart 50.jpeg" --out out/test.json
```

`--skip-ocr` now hard-abstains by default (no VLM call) unless you opt in with `--allow-vlm-without-ocr`.

## Batch Run (test-images)

Run all images in `test-images/` with one command:

```powershell
python batch_run.py --images-dir test-images --out-dir out
```

Each image gets its own output folder under `out/` (for example `out/01_chart_31/`) containing `result.json` and `ocr_tokens.json`. A run summary is written to `out/batch_summary.json`.

## Dedicated endpoint config

```env
FRIENDLI_BASE_URL=https://api.friendli.ai/dedicated/v1
FRIENDLI_MODEL=depemikqp6eh783
```

On Dedicated, `FRIENDLI_MODEL` must be the endpoint id. If you redeploy and the endpoint id changes, update `FRIENDLI_MODEL`.

## Environment variables

- `FRIENDLI_TOKEN` (required)
- `FRIENDLI_BASE_URL` (default: `https://api.friendli.ai/dedicated/v1`)
- `FRIENDLI_MODEL` (default: `depemikqp6eh783`)
- `OCR_MODEL_ID` (default: `rootsautomation/GutenOCR-3B`)
- `OCR_MAX_NEW_TOKENS` (default: `4096`) for local OCR generation length/speed
- `OCR_MAX_ITEMS` (default: `250`) cap for OCR tokens requested in JSONL output
- `MAX_TOKENS` (default: `1500`)

## Troubleshooting

- If you see `RuntimeError: operator torchvision::nms does not exist`, your `torch` and `torchvision` versions are mismatched.
- Recreate a clean venv and reinstall from `requirements.txt`.
- If you see `A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x`, install `numpy<2` in the venv and reinstall requirements.
- If you see an error that `device_map="auto"` requires `accelerate`, install dependencies again (or run `pip install accelerate`).
