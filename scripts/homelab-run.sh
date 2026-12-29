#!/usr/bin/env bash
# Sync the local working tree to homelab and optionally execute a command inside the ROCm devShell.
#
# Usage:
#   ./scripts/homelab-run.sh <command> [args...]
#   ./scripts/homelab-run.sh --sync-only
#   ./scripts/homelab-run.sh --tmux <session> <command> [args...]
#
# Examples:
#   ./scripts/homelab-run.sh --sync-only
#   ./scripts/homelab-run.sh --tmux train-sanity torchrun --standalone --nproc_per_node=2 scripts/train.py --preset sanity --phase base --run-name sanity_base_v1 --max-tokens 6000000000

set -euo pipefail

SYNC_ONLY=0
TMUX_SESSION=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --sync-only)
      SYNC_ONLY=1
      shift
      ;;
    --tmux)
      if [ "$#" -lt 2 ]; then
        echo "Error: --tmux requires a session name" >&2
        exit 1
      fi
      TMUX_SESSION="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    --)
      shift
      break
      ;;
    *)
      break
      ;;
  esac
done

if [ "${SYNC_ONLY}" -eq 0 ] && [ "$#" -lt 1 ]; then
  echo "Usage: $0 [--sync-only | --tmux <session>] <command> [args...]" >&2
  exit 1
fi

REMOTE_HOST="${HOMELAB_HOST:-homelab}"
REMOTE_DIR="${HOMELAB_DIR:-~/dev/chatter-llm-sync}"
REMOTE_STATE_DIR="${HOMELAB_STATE_DIR:-~/dev/chatter-llm-state}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "[sync] ${REPO_ROOT} -> ${REMOTE_HOST}:${REMOTE_DIR}"
ssh "${REMOTE_HOST}" "mkdir -p ${REMOTE_DIR}"
rsync -az --delete \
  --exclude '.git/' \
  --exclude '.direnv/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  --exclude '.pytest_cache/' \
  --exclude '/data' \
  --exclude '/checkpoints' \
  --exclude '/runs' \
  "${REPO_ROOT}/" "${REMOTE_HOST}:${REMOTE_DIR}/"

# Keep heavy mutable state (shards, runs, checkpoints) and a minimal 2-file .flake dir
# outside REMOTE_DIR so `nix develop path:...` never copies 80+ GB into /nix/store.
REMOTE_STATE_ABS="$(ssh "${REMOTE_HOST}" "bash -lc 'set -euo pipefail
  SYNC_DIR=${REMOTE_DIR}
  STATE_DIR=${REMOTE_STATE_DIR}
  mkdir -p \"\$STATE_DIR\"/{data,runs,checkpoints,.flake}
  for d in data runs checkpoints; do
    if [ ! -e \"\$SYNC_DIR/\$d\" ] || [ -L \"\$SYNC_DIR/\$d\" ]; then
      ln -sfn \"\$STATE_DIR/\$d\" \"\$SYNC_DIR/\$d\"
    fi
  done
  for f in flake.nix flake.lock; do
    cmp -s \"\$SYNC_DIR/\$f\" \"\$STATE_DIR/.flake/\$f\" || cp -f \"\$SYNC_DIR/\$f\" \"\$STATE_DIR/.flake/\$f\"
  done
  printf \"%s\" \"\$STATE_DIR\"
'")"

if [ "${SYNC_ONLY}" -eq 1 ]; then
  echo "[sync] done"
  exit 0
fi

# Safely shell-quote the user's command for remote execution
REMOTE_CMD=""
for arg in "$@"; do
  printf -v escaped '%q' "$arg"
  REMOTE_CMD="${REMOTE_CMD} ${escaped}"
done

INNER="set -euo pipefail; cd ${REMOTE_DIR}; if command -v rocm-smi >/dev/null 2>&1; then rocm-smi --showmeminfo vram || true; fi; exec nix develop path:${REMOTE_STATE_ABS}/.flake#rocm --command${REMOTE_CMD}"
printf -v ESCAPED_INNER '%q' "${INNER}"

if [ -n "${TMUX_SESSION}" ]; then
  if [[ ! "${TMUX_SESSION}" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "Error: tmux session name must match [A-Za-z0-9._-]+, got '${TMUX_SESSION}'" >&2
    exit 1
  fi
  INNER_B64="$(printf '%s' "${INNER}" | base64 -w0)"
  echo "[homelab] launching detached tmux session '${TMUX_SESSION}'"
  ssh "${REMOTE_HOST}" "bash -lc '
    if tmux has-session -t ${TMUX_SESSION} 2>/dev/null; then
      echo \"Error: tmux session ${TMUX_SESSION} already exists (attach: ssh -t ${REMOTE_HOST} tmux attach -t ${TMUX_SESSION})\" >&2
      exit 1
    fi
    tmux new-session -d -s ${TMUX_SESSION} \"bash -lc \\\"\$(printf %s ${INNER_B64} | base64 -d)\\\"\" \\; set-option -t ${TMUX_SESSION} remain-on-exit on >/dev/null
  '"
  echo "[homelab] started! attach anytime: ssh -t ${REMOTE_HOST} tmux attach -t ${TMUX_SESSION}"
  exit 0
fi

SSH_OPTS=()
if [ -t 0 ]; then
  SSH_OPTS+=(-t)
fi

echo "[homelab] checking GPU VRAM and launching inside nix develop path:${REMOTE_STATE_ABS}/.flake#rocm"
ssh "${SSH_OPTS[@]}" "${REMOTE_HOST}" "bash -lc ${ESCAPED_INNER}"
