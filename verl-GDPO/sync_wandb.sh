#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WANDB_DIR="${WANDB_DIR:-${SCRIPT_DIR}/wandb}"
WANDB_BIN="${WANDB_BIN:-/mlx_devbox/users/xiangchi.yuan/miniconda3/envs/toolrl/bin/wandb}"
TRAIN_SCRIPT="${TRAIN_SCRIPT:-${SCRIPT_DIR}/train_gdpo.sh}"

export HOME="${HOME:-/mlx_devbox/users/xiangchi.yuan}"

if [[ -z "${WANDB_API_KEY:-}" ]]; then
  if [[ -f "${TRAIN_SCRIPT}" ]]; then
    WANDB_API_KEY="$(python3 - <<PY
import re
path = "${TRAIN_SCRIPT}"
text = open(path).read()
match = re.search(r'export WANDB_API_KEY="([^"]+)"', text)
print(match.group(1) if match else "")
PY
)"
    export WANDB_API_KEY
  fi
fi

if [[ -z "${WANDB_API_KEY:-}" ]]; then
  echo "ERROR: WANDB_API_KEY is not set and could not be parsed from ${TRAIN_SCRIPT}" >&2
  exit 1
fi

if [[ ! -x "${WANDB_BIN}" ]]; then
  echo "ERROR: wandb binary not found or not executable: ${WANDB_BIN}" >&2
  echo "Use WANDB_BIN=/path/to/wandb ${0} ... to override." >&2
  exit 1
fi

# sync 必须走 online；训练时可用 WANDB_MODE=offline，但同步时不要继承 offline。
unset WANDB_MODE

usage() {
  cat <<EOF
Usage:
  $0                         # sync latest local/offline wandb run
  $0 --latest                # sync latest local/offline wandb run
  $0 --all                   # sync all local/offline wandb runs containing run-*.wandb
  $0 wandb/offline-run-xxxx  # sync specified run dir(s)

Env overrides:
  WANDB_DIR=${WANDB_DIR}
  WANDB_BIN=${WANDB_BIN}
  TRAIN_SCRIPT=${TRAIN_SCRIPT}
EOF
}

collect_runs() {
  local mode="${1}"
  local -a runs=()
  local dir

  while IFS= read -r dir; do
    [[ -n "${dir}" ]] && runs+=("${dir}")
  done < <(python3 - <<PY
from pathlib import Path
base = Path("${WANDB_DIR}")
if base.exists():
    dirs = []
    for d in base.iterdir():
        if not d.is_dir():
            continue
        if not (d.name.startswith("offline-run-") or d.name.startswith("run-")):
            continue
        if any(d.glob("run-*.wandb")):
            dirs.append(d)
    dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    if "${mode}" == "latest":
        dirs = dirs[:1]
    for d in dirs:
        print(d)
PY
)

  printf '%s\n' "${runs[@]}"
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

declare -a RUNS=()
case "${1:---latest}" in
  --latest)
    mapfile -t RUNS < <(collect_runs latest)
    ;;
  --all)
    mapfile -t RUNS < <(collect_runs all)
    ;;
  *)
    RUNS=("$@")
    ;;
esac

if [[ "${#RUNS[@]}" -eq 0 ]]; then
  echo "ERROR: no wandb run dirs found under ${WANDB_DIR}" >&2
  exit 1
fi

echo "Using wandb binary: ${WANDB_BIN}"
echo "W&B dir: ${WANDB_DIR}"

for run_dir in "${RUNS[@]}"; do
  if [[ ! -d "${run_dir}" ]]; then
    echo "WARN: skip non-directory: ${run_dir}" >&2
    continue
  fi
  if ! compgen -G "${run_dir}/run-*.wandb" >/dev/null; then
    echo "WARN: skip ${run_dir}, no run-*.wandb found" >&2
    continue
  fi

  echo "============================================================"
  echo "Syncing ${run_dir}"
  "${WANDB_BIN}" sync "${run_dir}"
done
