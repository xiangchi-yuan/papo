#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage:
  scripts/sync_wandb_offline_runs.sh [--wandb-dir DIR] [--action skip|archive|delete] [--archive-dir DIR] [--dry-run]

Sync local W&B offline runs one by one. Runs rejected by W&B because their run id
was previously deleted are detected and skipped, archived, or deleted.

Defaults:
  --wandb-dir wandb
  --action skip
  --archive-dir wandb/deleted-runs

Environment:
  WANDB_SYNC_CMD can override the command used for sync.
  By default this script uses: PYTHONNOUSERSITE=1 python -m wandb sync
USAGE
}

wandb_dir="wandb"
action="skip"
archive_dir="wandb/deleted-runs"
dry_run=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --wandb-dir)
            wandb_dir=${2:?--wandb-dir requires a value}
            shift 2
            ;;
        --action)
            action=${2:?--action requires a value}
            shift 2
            ;;
        --archive-dir)
            archive_dir=${2:?--archive-dir requires a value}
            shift 2
            ;;
        --dry-run)
            dry_run=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

case "$action" in
    skip|archive|delete) ;;
    *)
        echo "Invalid --action: $action" >&2
        exit 2
        ;;
esac

if [[ ! -d "$wandb_dir" ]]; then
    echo "W&B directory does not exist: $wandb_dir" >&2
    exit 1
fi

sync_cmd=${WANDB_SYNC_CMD:-"PYTHONNOUSERSITE=1 python -m wandb sync"}

shopt -s nullglob
offline_runs=("$wandb_dir"/offline-run-*)
if [[ ${#offline_runs[@]} -eq 0 ]]; then
    echo "No offline runs found under $wandb_dir"
    exit 0
fi

ok_count=0
skipped_deleted_count=0
failed_count=0

for run_dir in "${offline_runs[@]}"; do
    [[ -d "$run_dir" ]] || continue
    run_name=$(basename "$run_dir")
    echo "==> Syncing $run_name"

    if [[ "$dry_run" -eq 1 ]]; then
        echo "dry-run: $sync_cmd '$run_dir'"
        continue
    fi

    log_file=$(mktemp)
    set +e
    bash -lc "$sync_cmd \"\$1\"" _ "$run_dir" >"$log_file" 2>&1
    status=$?
    set -e

    if [[ "$status" -eq 0 ]]; then
        cat "$log_file"
        rm -f "$log_file"
        ((ok_count += 1))
        echo "OK: $run_name"
        continue
    fi

    if rg -q "previously created and deleted|<Response \\[409\\]>|Error while calling W&B API: run .* deleted" "$log_file"; then
        cat "$log_file"
        ((skipped_deleted_count += 1))
        case "$action" in
            skip)
                echo "SKIP deleted remote run id: $run_name"
                ;;
            archive)
                mkdir -p "$archive_dir"
                target="$archive_dir/$run_name"
                if [[ -e "$target" ]]; then
                    target="$archive_dir/${run_name}.$(date +%Y%m%d%H%M%S)"
                fi
                mv "$run_dir" "$target"
                echo "ARCHIVED deleted remote run id: $run_name -> $target"
                ;;
            delete)
                rm -rf "$run_dir"
                echo "DELETED local run with deleted remote id: $run_name"
                ;;
        esac
        rm -f "$log_file"
        continue
    fi

    cat "$log_file"
    rm -f "$log_file"
    ((failed_count += 1))
    echo "FAILED: $run_name (exit $status)" >&2
done

echo "Summary: synced=$ok_count deleted_remote=$skipped_deleted_count failed=$failed_count"

if [[ "$failed_count" -gt 0 ]]; then
    exit 1
fi
