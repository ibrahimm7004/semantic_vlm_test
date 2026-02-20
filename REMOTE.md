# Vast.ai Run Guide

Run these steps on your Vast.ai PyTorch instance (host Python + venv, no Docker).

## 1) Clone and enter repo

```bash
git clone <your-repo-url>
cd semantic_vlm_test
```

## 2) Configure env

```bash
cp .env.example .env
```

Set `FRIENDLI_TOKEN` inside `.env`.

## Dedicated endpoint config

```env
FRIENDLI_BASE_URL=https://api.friendli.ai/dedicated/v1
FRIENDLI_MODEL=depemikqp6eh783
```

On Dedicated, `FRIENDLI_MODEL` must be the endpoint id. If the endpoint is redeployed and id changes, update `FRIENDLI_MODEL`.

## 3) Recommended runtime env vars

```bash
export HF_HOME=/workspace/.cache/huggingface
export TRANSFORMERS_CACHE=/workspace/.cache/huggingface
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

## 4) Create venv and install deps

```bash
./setup_venv.sh
```

This setup keeps `requirements.txt` unchanged and installs `requirements-core.txt` (without torch) so host PyTorch can be reused.
If you get `Permission denied`, run: `chmod +x setup_venv.sh run_remote.sh`.

## 5) Smoke test first

```bash
python smoke_test.py
```

## 6) Run pipeline

```bash
./run_remote.sh --image "chart 50.jpeg" --out out/result.json
```

## 7) Batch all test images with one command

```bash
chmod +x run_remote_batch.sh
./run_remote_batch.sh --images-dir test-images --out-dir out
```

This runs each image sequentially and stores outputs in per-image subfolders under `out/`.
