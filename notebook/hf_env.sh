#!/bin/bash
# Fallback environment: Transformers, the versions named in the official model card.
cd "${WORK:-/content}" || exit 1
uv venv -q --python 3.12 h && uv pip install -q --python h/bin/python torch==2.10.0 torchvision transformers==4.57.6 accelerate einops pillow requests pymupdf pyarrow onnxruntime pytesseract
echo "hf env rc=$? $(date +%T)"; touch hf.done
