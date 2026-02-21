# semantic_vlm_test

Local OCR + semantic extraction pipeline for trading-chart images.

## What it does

1. Runs GutenOCR locally (`rootsautomation/GutenOCR-3B`) to get OCR tokens with bounding boxes.
   - OCR prompt requests truncation-resistant JSONL (`{"t": "...", "b": [x1,y1,x2,y2]}` per line) terminated by `__END__`.
   - Parser accepts:
     - JSONL of `{t,b}` lines ending with `__END__`
     - JSON array of `{t,b}` objects
     - JSON array of strings (bbox unavailable)
     - JSON array of bbox-only arrays (`[[x1,y1,x2,y2], ...]`) (parsed as no-text evidence)
     - Bracketed freeform comma list fallback (best-effort text tokenization)
2. Sends the original image (as base64 data URL) and OCR JSON to Qwen via Friendli OpenAI-compatible API.
3. Saves:
   - final result JSON to `--out` (or next to image if omitted)
   - intermediate OCR output to `ocr_tokens.json` beside the output file

## Per-Image Diagnostics

`ocr_tokens.json` now includes high-signal OCR diagnostics:
- `raw_len_chars`, `raw_head`, `raw_tail`
- `parse_strategy_used` (`jsonl` | `array` | `array_strings` | `salvage` | `fail` | `skip`)
- `parse_strategy_used` may also be `array_bbox_only`, `array_bbox_only_salvage`, or `bracket_list_fallback`
- `ended_with_sentinel`, `complete_lines_parsed`, `salvaged_partial`
- `token_count_total`, `token_count_numeric_like`, `bbox_present_rate`
- `ocr_has_text` indicates whether OCR included token text evidence (bbox-only modes set this `false`)
- `ocr_meta` (`model_name`, `max_new_tokens`, `max_items`, `temperature`, `top_p`, `prompt_version_ocr`)

Use these first when OCR fails: check `parse_strategy_used`, `ended_with_sentinel`, and `raw_tail`.

`result.json` debug now includes grounding and request metadata:
- `sent_ocr_token_count` vs `used_ocr_token_count`
- `grounding_policy`
- `vlm_provider`, `vlm_model`, `vlm_base_url`
- `ocr_engine`, `ocr_parse_ok`, `ocr_error`
- `prompt_version_vlm`, `prompt_version_ocr`
- `validation_errors`
- `evidence_snippet` (small OCR token-text sample)

`env.json` is also written per run (next to `result.json` and `ocr_tokens.json`) with runtime details:
- python/platform
- torch/torchvision/cuda versions
- gpu availability/name/count
- prompt versions and Friendli base/model (no token)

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
Use a PyTorch template and keep template-provided `torch`/`torchvision` by default.
`setup_venv.sh` installs only core dependencies unless you explicitly run `INSTALL_TORCH=1 ./setup_venv.sh`.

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

`out/batch_summary.json` now separates:
- `run_health`: total/ok/failed, `ok_rate`, missing/invalid result counts.
- `quality`: `ocr_parse_ok_rate`, `nonempty_token_rate`, `jsonl_sentinel_rate`, `salvage_rate`, `parse_strategy_counts`, token count stats (`sent_ocr_token_count_stats`, `used_ocr_token_count_stats`, `token_count_numeric_like_stats`), `abstain_rate`, `schema_valid_rate`, `trade_plan_consistency_rate`, and `abstain_reason_counts`.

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
- `OCR_MAX_ITEMS` (default: `150`) cap for OCR tokens requested in JSONL output
- `MAX_TOKENS` (default: `1500`)
- `PROMPT_VERSION_VLM` (default: `vlm_prompt_v1`) appears in output debug metadata
- `PROMPT_VERSION_OCR` (default: `ocr_prompt_v1`) appears in output debug metadata
- `FRIENDLI_SEED` (optional) if Friendli endpoint supports seeded deterministic decoding

## Determinism

- VLM request is sent with `temperature=0` and `top_p=1`.
- `FRIENDLI_SEED` is passed only if set.
- Output JSON files are written with stable key ordering.
- Debug metadata includes `prompt_version_vlm` and `prompt_version_ocr` for reproducible comparisons.
- Numeric outputs are enforced as OCR-grounded in code: values are kept only when matched to sent OCR token text; otherwise affected subtrees are nulled/dropped with `not_ocr_grounded:*` abstain reasons.
- Bbox-only OCR outputs are parsed (not treated as parse failure) but still enforced as ungrounded due to missing text evidence.

## Troubleshooting

- If you see `RuntimeError: operator torchvision::nms does not exist`, your `torch` and `torchvision` versions are mismatched.
- Recreate a clean venv and reinstall from `requirements.txt`.
- If you see `A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x`, install `numpy<2` in the venv and reinstall requirements.
- If you see an error that `device_map="auto"` requires `accelerate`, install dependencies again (or run `pip install accelerate`).
