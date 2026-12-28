#!/bin/bash
# Same steps as vllm_patch/launch_vllm.sh in the official model repository, without Docker.
W="${WORK:-/content}"; M="${1:-$W/Patram}"; SITE=$("$W/v/bin/python" -c "import vllm,os;print(os.path.dirname(vllm.__file__))" 2>/dev/null | tail -1)
cp "$M/vllm_patch/patram15_vllm0.30.0_patched.py" "$SITE/model_executor/models/patram15.py"
VLLM_SITE="$SITE" "$W/v/bin/python" "$M/vllm_patch/register_arch.py"
exec "$W/v/bin/vllm" serve "$M" --served-model-name patram --port 8000 --dtype bfloat16 --max-model-len 32768 --max-num-batched-tokens 32768 \
  --gpu-memory-utilization 0.90 --limit-mm-per-prompt '{"image": 5, "video": 0}' \
  --chat-template "$M/vllm_patch/chat_template_trained.jinja" --trust-remote-code
