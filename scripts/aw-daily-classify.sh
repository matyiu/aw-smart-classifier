#!/usr/bin/env bash
set -euo pipefail

BIN="${AW_SC_BIN:-/home/rjeffvalle/Projects/aw-smart-classifier/aw-smart-classifier}"
STATE_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/aw-smart-classifier"
BACKUP_DIR="$STATE_DIR/backups"
LOG="$STATE_DIR/daily.log"
APPLY_FLAG=()
if [ "${AW_SC_APPLY:-0}" = "1" ]; then
  APPLY_FLAG=(--apply)
fi

mkdir -p "$STATE_DIR" "$BACKUP_DIR"

if ! curl -sf http://localhost:5600/api/0/info >/dev/null 2>&1; then
  echo "[$(date -Is)] ActivityWatch not reachable on localhost:5600, skipping." >> "$LOG"
  exit 0
fi

echo "=== [$(date -Is)] Daily Tier 1 decision run ===" >> "$LOG"
"$BIN" \
  --mode uncategorized \
  --min-minutes "${AW_SC_MIN_MINUTES:-5}" \
  --decision-model zaharinea/T-Decision-1-2B-SystemOne-GGUF \
  --decision-file T-Decision-1-2B-SystemOne-Q4_K_M.gguf \
  --decision-conf "${AW_SC_DECISION_CONF:-0.70}" \
  --decision-margin "${AW_SC_DECISION_MARGIN:-0.70}" \
  --ctx 4096 \
  --cache-type f16 \
  --backup-dir "$BACKUP_DIR" \
  "${APPLY_FLAG[@]}" >> "$LOG" 2>&1

if command -v notify-send >/dev/null 2>&1; then
  summary=$(grep -E "Auto-accepted" "$LOG" | tail -n1 || echo "Daily classification finished.")
  notify-send "aw-smart-classifier (daily)" "$summary"
fi
