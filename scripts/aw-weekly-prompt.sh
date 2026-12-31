#!/usr/bin/env bash
set -euo pipefail

BIN="${AW_SC_BIN:-/home/rjeffvalle/Projects/aw-smart-classifier/aw-smart-classifier}"
SCRIPT_PATH="$(realpath "$0")"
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

schedule_later() {
  local delay="$1"
  local label="$2"
  if command -v systemd-run >/dev/null 2>&1; then
    systemd-run --user --unit="aw-weekly-snooze-$(date +%s)" --on-active="$delay" \
      --setenv="AW_SC_APPLY=${AW_SC_APPLY:-0}" \
      --setenv="DISPLAY=${DISPLAY:-}" \
      --setenv="WAYLAND_DISPLAY=${WAYLAND_DISPLAY:-}" \
      --setenv="DBUS_SESSION_BUS_ADDRESS=${DBUS_SESSION_BUS_ADDRESS:-}" \
      "$SCRIPT_PATH" --no-prompt >> "$LOG" 2>&1
    echo "[$(date -Is)] Scheduled weekly pass: ${label} (${delay})." >> "$LOG"
    command -v notify-send >/dev/null 2>&1 && notify-send "aw-smart-classifier (weekly)" "Scheduled to run ${label}."
  else
    echo "[$(date -Is)] systemd-run not available; cannot schedule ${label}." >> "$LOG"
  fi
}

if [ "${1:-}" != "--no-prompt" ] && command -v zenity >/dev/null 2>&1; then
  extra=()
  if [ -n "${AW_SC_PROMPT_TIMEOUT:-}" ]; then
    extra+=(--timeout="$AW_SC_PROMPT_TIMEOUT")
  fi
  choice=$(zenity --list --radiolist \
    --title="ActivityWatch Weekly Classification" \
    --width=460 --height=290 \
    --ok-label="Confirm" \
    --cancel-label="Skip" \
    --text="Weekly pass (Tier 1 T-Decision-1-2B → Tier 2 Qwen3.5-4B Q5_K_M on GPU).\nMode: ${MODE_LABEL}\nWhen would you like to run it?" \
    --column="" --column="Option" --column="Details" \
    TRUE  "Run now"        "Start immediately (decision model, then Qwen3.5-4B)" \
    FALSE "In 1 hour"      "Schedule via systemd-run" \
    FALSE "In 3 hours"     "Schedule via systemd-run" \
    FALSE "Tomorrow"       "Schedule 24h from now" \
    FALSE "Skip this week" "Do nothing (won't touch GPU)" \
    "${extra[@]}" 2>/dev/null) || {
      echo "[$(date -Is)] Weekly prompt dismissed/skipped." >> "$LOG"
      exit 0
    }

  case "$choice" in
    "Run now") ;;
    "In 1 hour")  schedule_later "1h"  "in 1 hour";  exit 0 ;;
    "In 3 hours") schedule_later "3h"  "in 3 hours"; exit 0 ;;
    "Tomorrow")   schedule_later "24h" "tomorrow";   exit 0 ;;
    *)            echo "[$(date -Is)] User skipped weekly pass." >> "$LOG"; exit 0 ;;
  esac
fi

echo "=== [$(date -Is)] Weekly Hybrid Run START (${MODE_LABEL}) ===" >> "$LOG"
command -v notify-send >/dev/null 2>&1 && notify-send "aw-smart-classifier (weekly)" "Step 1/2: Running T-Decision-1-2B-SystemOne..."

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

command -v notify-send >/dev/null 2>&1 && notify-send "aw-smart-classifier (weekly)" "Step 2/2: Running Qwen3.5-4B Q5_K_M on remaining items..."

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
summary=$(grep -E "Valid proposals:" "$LOG" | tail -n1 || echo "Weekly hybrid pass finished.")
echo "=== [$(date -Is)] Weekly Hybrid Run DONE ===" >> "$LOG"
command -v notify-send >/dev/null 2>&1 && notify-send "aw-smart-classifier (weekly)" "Done: $summary"
