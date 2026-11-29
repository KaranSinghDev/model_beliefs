#!/usr/bin/env bash
# Install dependencies and launch either experiment from a fresh instance.
# VENV overrides the experiment's virtual environment. CPU_ONLY=1 installs CPU torch.
set -euo pipefail
cd "$(dirname "$0")"

usage() {
  echo "Usage: $0 leakage [runner options] | steering [stage] [steering options]"
  echo "Examples: $0 leakage --smoke"
  echo "          $0 steering baseline --model qwen3_8b"
  echo "Use <experiment> --help for its options."
}

case "${1:-}" in
  leakage)
    module=belief_leakage.runner
    VENV="${VENV:-.venv-experiment}"
    ;;
  steering)
    module=steering.run
    VENV="${VENV:-.venv-steering}"
    ;;
  -h|--help) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac
experiment=$1
shift
runner_args=()
for arg in "$@"; do
    case "$arg" in
        --install-agents) echo "Install development CLIs separately before launching the experiment." >&2; exit 2 ;;
        --no-install-agents) ;;
        *) runner_args+=("$arg") ;;
    esac
done
set -- "${runner_args[@]}"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
[ -x "$VENV/bin/python" ] || uv venv --python 3.11 "$VENV"
if [ "${CPU_ONLY:-0}" = 1 ]; then
  uv pip install --python "$VENV/bin/python" torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
fi
if [ "$experiment" = steering ]; then
  uv pip install --python "$VENV/bin/python" -r requirements/steering.txt
elif [ "${CPU_ONLY:-0}" = 1 ]; then
  uv pip install --python "$VENV/bin/python" -r requirements/experiment.txt
elif [ "$(uname -s)-$(uname -m)" = Linux-x86_64 ]; then
  # Every package pinned, vLLM's dependencies at versions from its release (requirements/lock-cuda.txt).
  uv pip install --python "$VENV/bin/python" -r requirements/lock-cuda.txt
  export HF_HUB_ENABLE_HF_TRANSFER=1
else
  uv pip install --python "$VENV/bin/python" -r requirements/experiment.txt -r requirements/gpu.txt
  export HF_HUB_ENABLE_HF_TRANSFER=1
fi

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
exec "$VENV/bin/python" -m "$module" "$@"
