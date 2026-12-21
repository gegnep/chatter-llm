#!/usr/bin/env bash
# Sync the local working tree to homelab and execute a command inside the ROCm devShell.
# Usage: ./scripts/homelab-run.sh <command> [args...]
# Example: ./scripts/homelab-run.sh python -c "import torch; print(torch.__version__, torch.cuda.device_count())"

set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <command> [args...]" >&2
  exit 1
fi

REMOTE_HOST="${HOMELAB_HOST:-homelab}"
REMOTE_DIR="${HOMELAB_DIR:-~/dev/chatter-llm-sync}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "[sync] ${REPO_ROOT} -> ${REMOTE_HOST}:${REMOTE_DIR}"
ssh "${REMOTE_HOST}" "mkdir -p ${REMOTE_DIR}"
rsync -az --delete \
  --exclude '.git/' \
  --exclude '.direnv/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  --exclude '.pytest_cache/' \
  --exclude 'data/' \
  --exclude 'checkpoints/' \
  --exclude 'runs/' \
  "${REPO_ROOT}/" "${REMOTE_HOST}:${REMOTE_DIR}/"

# Safely shell-quote the user's command for remote execution
REMOTE_CMD=""
for arg in "$@"; do
  printf -v escaped '%q' "$arg"
  REMOTE_CMD="${REMOTE_CMD} ${escaped}"
done

SSH_OPTS=()
if [ -t 0 ]; then
  SSH_OPTS+=(-t)
fi

echo "[homelab] checking GPU VRAM and launching inside nix develop path:.#rocm"
INNER="set -euo pipefail; cd ${REMOTE_DIR}; if command -v rocm-smi >/dev/null 2>&1; then rocm-smi --showmeminfo vram || true; fi; exec nix develop path:.#rocm --command${REMOTE_CMD}"
printf -v ESCAPED_INNER '%q' "${INNER}"
ssh "${SSH_OPTS[@]}" "${REMOTE_HOST}" "bash -lc ${ESCAPED_INNER}"
