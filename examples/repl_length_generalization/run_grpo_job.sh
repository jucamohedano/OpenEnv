#!/usr/bin/env bash
set -euo pipefail

example=$1
output=$2
adapter=$3
shift 3
work=$(mktemp -d)
child_pid=''
cleanup() {
  if [[ -n "$child_pid" ]]; then
    kill "$child_pid" 2>/dev/null || true
    wait "$child_pid" 2>/dev/null || true
  fi
  rm -rf "$work"
}
trap cleanup EXIT
export PYTHONUNBUFFERED=1 UV_NO_PROGRESS=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false VLLM_USE_FLASHINFER_SAMPLER=0
export REPL_CODE_EXECUTION_TIMEOUT_SECONDS=180
export TRACKIO_DIR="$output/trackio" TRACKIO_STORAGE_MODE=jsonl

uv venv --python 3.12 "$work/venv"
python="$work/venv/bin/python"
"$python" - "$example/repl_grpo.py" > "$work/requirements.txt" <<'PY'
import sys
import tomllib
from pathlib import Path

source = Path(sys.argv[1]).read_text().split('# /// script\n', 1)[1].split('# ///\n', 1)[0]
print('\n'.join(tomllib.loads('\n'.join(line.removeprefix('# ') for line in source.splitlines()))['dependencies']))
PY
uv pip install --python "$python" -r "$work/requirements.txt" 'flash-linear-attention[cuda]==0.6.0'

executor=$("$python" -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("repl_env").origin).parent / "server/python_executor.py")')
patch --batch --quiet --fuzz=0 "$executor" "$example/patches/repl-code-timeout.patch"

base=$("$python" - <<'PY'
from huggingface_hub import snapshot_download

print(snapshot_download('Qwen/Qwen3.5-4B', revision='851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'))
PY
)
"$python" "$example/repl_grpo.py" merge --base-model "$base" \
  --adapter "$adapter" --output-dir "$work/root"

"$python" -m vllm.entrypoints.openai.api_server --model "$base" \
  --served-model-name Qwen/Qwen3.5-4B --host 127.0.0.1 --port 8001 \
  --max-model-len 8192 --max-num-seqs 8 --gpu-memory-utilization 0.19 --enforce-eager &
child_pid=$!
for ((attempt = 0; attempt < 120; attempt++)); do
  if curl -fsS --max-time 3 http://127.0.0.1:8001/health >/dev/null 2>&1; then break; fi
  if ! kill -0 "$child_pid" 2>/dev/null; then wait "$child_pid"; exit 1; fi
  sleep 5
done
curl -fsS --max-time 3 http://127.0.0.1:8001/health >/dev/null

"$python" "$example/repl_grpo.py" train --model "$work/root" \
  --child-url http://127.0.0.1:8001/v1 --output-dir "$output/adapter" "$@"
