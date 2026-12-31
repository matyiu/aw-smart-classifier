#!/usr/bin/env bash
set -euo pipefail

BIN="${AW_SC_BIN:-/home/rjeffvalle/Projects/aw-smart-classifier/aw-smart-classifier}"
STATE_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/aw-smart-classifier"
BACKUP_DIR="$STATE_DIR/backups"
LOG="$STATE_DIR/weekly.log"
STAMP="$STATE_DIR/last-weekly-ok"
APPLY_FLAG=()
if [ "${AW_SC_APPLY:-0}" = "1" ]; then
  APPLY_FLAG=(--apply)
fi

mkdir -p "$STATE_DIR" "$BACKUP_DIR"

if ! curl -sf http://localhost:5600/api/0/info >/dev/null 2>&1; then
  exit 0
fi

MODE_LABEL="dry-run"
if [ "${AW_SC_APPLY:-0}" = "1" ]; then
  MODE_LABEL="apply (with backup)"
fi

if command -v zenity >/dev/null 2>&1; then
  if ! zenity --question \
    --title="ActivityWatch Weekly Classification" \
    --width=420 \
    --ok-label="Run Now" \
    --cancel-label="Later" \
    --text="Your weekly deep pass (Qwen3.5-4B Q5_K_M on GPU, ~1–2 min) is ready.\n\nMode: ${MODE_LABEL}\nRun it now, or skip until later?"; then
    echo "[$(date -Is)] User deferred weekly deep pass." >> "$LOG"
    exit 0
  fi
fi

echo "=== [$(date -Is)] Weekly Tier 2 deep run (${MODE_LABEL}) ===" >> "$LOG"
if command -v notify-send >/dev/null 2>&1; then
  notify-send "aw-smart-classifier (weekly)" "Running Qwen3.5-4B Q5_K_M on uncategorized items..."
fi

"$BIN" \
  --mode uncategorized \
  --min-minutes "${AW_SC_MIN_MINUTES:-5}" \
  --model unsloth/Qwen3.5-4B-GGUF:Q5_K_M \
  --batch-size 12 \
  --ctx 4096 \
  --cache-type f16 \
  --explain before \
  --backup-dir "$BACKUP_DIR" \
  "${APPLY_FLAG[@]}" >> "$LOG" 2>&1

date -Is > "$STAMP"
if command -v notify-send >/dev/null 2>&1; then
  summary=$(grep -E "Valid proposals:" "$LOG" | tail -n1 || echo "Weekly classification finished.")
  notify-send "aw-smart-classifier (weekly)" "Done: $summary"
fi
