# OCR Failure Investigation Report (Latest Vast Batch)

Analyzed failing OCR folders from `vast-run-output/batch_summary.json` where `parse_strategy_used="fail"` and `sent_ocr_token_count=0`.

## Environment Check
All four failing folders have the same healthy runtime baseline (from each `env.json`): `torch 2.10.0+cu130`, `torchvision 0.25.0+cu130`, CUDA available on `NVIDIA GeForce RTX 4090`. This rules out torch/torchvision mismatch as the failure cause for these four samples.

## Per-Image Findings

| Image | Folder Path | raw_len_chars | raw_head snippet | raw_tail snippet | Diagnosed failure type | Recommended fix |
|---|---|---:|---|---|---|---|
| `chart 31.jpeg` | `vast-run-output/01_chart_31` | 4475 | `[[13, 10, 64, 19], [109, 10, 232, 18], [249, 10, 260, 19], [282, 10, 342, 19], [369, 10, 382, 19], [418, 10, 441, 19], [470, 10, 501, 19], [20, 38, 200, 47], [1...` | `47, 1169, 754], [1150, 747, 1169, 754], [1150, 747, 1169, 754], [1150, 747, 1169, 754], [1150, 747, 1169, 754], [1150, 747, 1169, 754], [1150, 747, 1169, 754], ...` | unexpected JSON shape + truncated JSON | Add parser branch for bbox-only nested arrays (`[[x1,y1,x2,y2], ...]`) and salvage complete inner arrays before truncation; keep JSONL mode but lower OCR_MAX_ITEMS to reduce truncation risk. |
| `chart 33.png` | `vast-run-output/03_chart_33` | 422 | `[Ethereum / U.S. Dollar, 1h, COINBASE, USD, Target, 3,868.60, 3,860.00, 3,850.00, Target, 3,840.00, 3,830.00, 3,820.00, Resistance, 3,810.14, 3,800.00, 3,796.23...` | `[Ethereum / U.S. Dollar, 1h, COINBASE, USD, Target, 3,868.60, 3,860.00, 3,850.00, Target, 3,840.00, 3,830.00, 3,820.00, Resistance, 3,810.14, 3,800.00, 3,796.23...` | non-JSON freeform text output (+ likely truncation; no closing `]`) | Tighten OCR prompt to force strict JSON output (quoted strings/objects only) and add fallback parser that extracts comma-delimited list items from bracketed freeform text when JSON decode fails. |
| `chart 47.png` | `vast-run-output/16_chart_47` | 917 | `[[9, 7, 317, 17], [14, 30, 433, 38], [1034, 31, 1057, 38], [1031, 53, 1066, 61], [1031, 90, 1066, 98], [1031, 127, 1066, 135], [1031, 164, 1066, 172], [1031, 20...` | `552, 867, 569], [1143, 552, 1160, 559], [7, 580, 30, 587], [73, 580, 88, 587], [104, 580, 121, 587], [128, 580, 145, 587], [139, 580, 156, 587], [200, 580, 207,...` | unexpected JSON shape (bbox-only nested arrays) | Treat bbox-only arrays as parseable OCR output (strategy `array_bbox_only`) and optionally map to placeholder tokens so pipeline can continue with deterministic abstain/grounding semantics. |
| `chart2.jpeg` | `vast-run-output/21_chart2` | 771 | `[[11, 11, 443, 24], [19, 41, 207, 54], [1127, 42, 1163, 53], [1005, 66, 1058, 77], [1123, 83, 1173, 95], [1123, 136, 1173, 149], [1123, 190, 1173, 203], [1123, ...` | `, [1123, 513, 1161, 525], [1123, 567, 1161, 579], [1123, 620, 1161, 632], [1123, 647, 1161, 658], [1123, 662, 1167, 673], [1123, 681, 1161, 692], [171, 721, 197...` | unexpected JSON shape (bbox-only nested arrays) | Same as chart_47: accept bbox-only nested arrays in parser and record parse strategy explicitly; optionally add lightweight image preprocessing to improve text token yield. |

## Parser Path Evidence

- `vast-run-output/01_chart_31`: `parse_strategy_used=fail`, `ended_with_sentinel=False`, `salvaged_partial=False`, `ocr_error=ocr_parse_failed_jsonl_and_array`; result hard-abstained with `abstain_reasons=[ocr_parse_failed, no_ocr_grounding]`, `debug.ocr_parse_ok=False`, `debug.sent_ocr_token_count=0`.
- `vast-run-output/03_chart_33`: `parse_strategy_used=fail`, `ended_with_sentinel=False`, `salvaged_partial=False`, `ocr_error=ocr_parse_failed_jsonl_and_array`; result hard-abstained with `abstain_reasons=[ocr_parse_failed, no_ocr_grounding]`, `debug.ocr_parse_ok=False`, `debug.sent_ocr_token_count=0`.
- `vast-run-output/16_chart_47`: `parse_strategy_used=fail`, `ended_with_sentinel=False`, `salvaged_partial=False`, `ocr_error=ocr_parse_failed_jsonl_and_array`; result hard-abstained with `abstain_reasons=[ocr_parse_failed, no_ocr_grounding]`, `debug.ocr_parse_ok=False`, `debug.sent_ocr_token_count=0`.
- `vast-run-output/21_chart2`: `parse_strategy_used=fail`, `ended_with_sentinel=False`, `salvaged_partial=False`, `ocr_error=ocr_parse_failed_jsonl_and_array`; result hard-abstained with `abstain_reasons=[ocr_parse_failed, no_ocr_grounding]`, `debug.ocr_parse_ok=False`, `debug.sent_ocr_token_count=0`.

## Source Image Quality Notes

- `chart 31.jpeg`: normal TradingView chart with medium text density; failure is format/truncation-driven, not image-quality-driven.
- `chart 33.png`: dark theme, label-heavy but still legible; output drifted into unquoted freeform list instead of JSON.
- `chart 47.png`: highly cluttered indicator-heavy chart; model returned bbox-only arrays (shape mismatch).
- `chart2.jpeg`: sparse white-background chart with minimal text annotations; model returned bbox-only arrays (shape mismatch).

## Prioritized Next Fixes

1. Add parser support for bbox-only nested arrays (`[[x1,y1,x2,y2], ...]`) with explicit strategy flag (highest impact: 3/4 failures include this shape, including one truncated case).
2. Add fallback extraction for bracketed freeform OCR lists (unquoted tokens) and keep strict JSON prompt constraints to reduce non-JSON drift.
3. Reduce truncation risk by tuning OCR output volume (`OCR_MAX_ITEMS`) and preserving salvage of complete units before cutoff.
