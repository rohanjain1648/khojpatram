#!/bin/bash
# GPU machine setup without any token: vLLM environment and Tesseract, installed in parallel.
cd "${WORK:-/content}" || exit 1
rm -f env.done
( uv venv -q --python 3.12 v && uv pip install -q --python v/bin/python vllm==0.30.0 requests pymupdf pyarrow onnxruntime pytesseract pillow einops > vllm.log 2>&1; echo "env rc=$? $(date +%T)" ) &
( (apt-get -qq update && apt-get -qq install -y tesseract-ocr) > apt.log 2>&1; echo "tesseract rc=$? $(date +%T)" ) &
wait
touch env.done
