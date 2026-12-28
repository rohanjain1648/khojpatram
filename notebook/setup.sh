#!/bin/bash
# Colab/Linux GPU setup: environment, official weights and Tesseract are fetched in parallel. Needs HF_TOKEN with gated-repo read access.
cd /content || exit 1
rm -f status.log
( uv venv -q --python 3.12 /content/v && uv pip install -q --python /content/v/bin/python vllm==0.30.0 requests pymupdf pyarrow onnxruntime pytesseract pillow einops > vllm.log 2>&1; echo "env rc=$? $(date +%T)" >> status.log ) &
( hf download bharatgenai/Patram1.5-7B --local-dir /content/Patram > dl.log 2>&1; echo "weights rc=$? $(date +%T)" >> status.log ) &
( (apt-get -qq update && apt-get -qq install -y tesseract-ocr) > apt.log 2>&1; echo "tesseract rc=$? $(date +%T)" >> status.log ) &
wait
cat status.log; tail -n 3 vllm.log dl.log
