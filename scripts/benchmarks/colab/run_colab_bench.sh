#!/usr/bin/env bash
set -euo pipefail

# Resumable, low-CU Google Colab benchmark runner for aw-smart-classifier.
#
# Accuracy invariants:
# - Scales llama-server -c to (BENCH_SLOTS * BENCH_CTX_PER_SLOT) so every parallel
#   slot keeps the exact same 4096-token context window as single-slot (-np 1).
# - Uses the exact same Q4_K_M weights, q4_0 KV cache (or configured cache type),
#   Flash Attention (-fa on), batch size (12), and dataset JSON.
# - Set BENCH_SLOTS=1 to fall back to strict single-slot sequential execution.
#
# Secret safety:
# - Never reads or writes a .env file on Google Drive.
# - Reads HF_TOKEN strictly from the process environment (e.g. Colab Secrets).

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
BENCH_DRIVE_DIR="${BENCH_DRIVE_DIR:-/content/drive/MyDrive/aw-bench}"
BIN_DIR="${BENCH_DRIVE_DIR}/bin"
MODEL_CACHE_DIR="${BENCH_DRIVE_DIR}/models"
RESULT_DIR="${BENCH_DRIVE_DIR}/results"
LOCAL_MODEL_DIR="${BENCH_LOCAL_MODEL_DIR:-/content/aw-models}"
DATASET_PATH="${BENCH_DATASET_PATH:-${REPO_ROOT}/testdata/benchmark_dataset.json}"

BENCH_RUNS="${BENCH_RUNS:-5}"
BENCH_SLOTS="${BENCH_SLOTS:-5}"
BENCH_CTX_PER_SLOT="${BENCH_CTX_PER_SLOT:-4096}"
BENCH_BATCH_SIZE="${BENCH_BATCH_SIZE:-12}"
BENCH_CACHE_TYPE="${BENCH_CACHE_TYPE:-q4_0}"
BENCH_EXTRA_CONFIGS="${BENCH_EXTRA_CONFIGS:-0}"
BENCH_PORT="${BENCH_PORT:-18080}"
DOWNLOAD_ONLY="${1:-}"

if [[ ! -f "$DATASET_PATH" ]]; then
  echo "error: dataset not found at ${DATASET_PATH}" >&2
  exit 1
fi

DEFAULT_VERSIONS=(
  "v1:7fe54c3"
  "v2:48db609"
  "v3:3325f8e"
  "v4:e0e10fa"
)
VERSIONS=()
for spec in "${DEFAULT_VERSIONS[@]}"; do
  VERSIONS+=("${spec%%:*}")
done
if [[ -n "${BENCH_EXTRA_VERSIONS:-}" ]]; then
  read -r -a EXTRA_ARR <<< "${BENCH_EXTRA_VERSIONS//,/ }"
  for entry in "${EXTRA_ARR[@]}"; do
    [[ -n "$entry" ]] && VERSIONS+=("${entry%%:*}")
  done
fi

# Exhaustive 4-model matrix (default: primary b12 / q4_0 config per model).
# Set BENCH_EXTRA_CONFIGS=1 to also include the extra Qwen3.5-2B b12/q8_0 & b16/q4_0 sweeps.
MODELS=(
  "qwen35-4b|unsloth/Qwen3.5-4B-GGUF|Q4_K_M"
  "qwen35-2b|unsloth/Qwen3.5-2B-GGUF|Q4_K_M"
  "granite-4.2-3b|ibm-granite/granite-4.2-3b-GGUF|Q4_K_M"
  "phi-4-mini|unsloth/Phi-4-mini-instruct-GGUF|Q4_K_M"
)

mkdir -p "$BIN_DIR" "$MODEL_CACHE_DIR" "$RESULT_DIR" "$LOCAL_MODEL_DIR"

download_model_gguf() {
  local slug="$1"
  local repo="$2"
  local quant="$3"
  local out_dir="${MODEL_CACHE_DIR}/${slug}"
  mkdir -p "$out_dir"

  python3 - "$repo" "$quant" "$out_dir" <<'PY'
import os
import sys
from pathlib import Path

repo, quant, out_dir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
existing = sorted(p for p in out_dir.glob("*.gguf") if "mmproj" not in p.name.lower() and p.stat().st_size > 0)
if existing:
    print(existing[0])
    sys.exit(0)

try:
    from huggingface_hub import HfApi, hf_hub_download
except ImportError as exc:
    sys.stderr.write("error: huggingface_hub is required to download GGUF models (pip install -q huggingface_hub)\n")
    raise exc

token = os.environ.get("HF_TOKEN") or None
api = HfApi(token=token)
files = api.list_repo_files(repo_id=repo, token=token)
candidates = [
    f for f in files
    if f.lower().endswith(".gguf")
    and "mmproj" not in f.lower()
    and quant.lower() in f.lower()
]
if not candidates:
    sys.stderr.write(f"error: no GGUF matching quant={quant} found in {repo}\n")
    sys.exit(1)

target = sorted(candidates, key=lambda s: (len(s), s))[0]
sys.stderr.write(f"[download] {repo} -> {target}\n")
path = hf_hub_download(
    repo_id=repo,
    filename=target,
    local_dir=str(out_dir),
    token=token,
)
print(path)
PY
}

if [[ "$DOWNLOAD_ONLY" == "--download-only" ]]; then
  echo "Pre-downloading all model GGUFs to ${MODEL_CACHE_DIR} (CPU-safe, 0 GPU CU)..."
  for entry in "${MODELS[@]}"; do
    IFS='|' read -r slug repo quant <<< "$entry"
    gguf_path="$(download_model_gguf "$slug" "$repo" "$quant")"
    echo "[ready] ${slug}: ${gguf_path}"
  done
  exit 0
fi

# Verify all version binaries are pre-built.
for ver in "${VERSIONS[@]}"; do
  if [[ ! -x "${BIN_DIR}/aw-bench-${ver}" ]]; then
    echo "error: missing ${BIN_DIR}/aw-bench-${ver}; run scripts/benchmarks/colab/build_versions.sh first." >&2
    exit 1
  fi
done

ensure_llama_server() {
  if [[ -x "${BIN_DIR}/llama-server" ]]; then
    echo "${BIN_DIR}/llama-server"
    return 0
  fi
  if command -v llama-server >/dev/null 2>&1; then
    command -v llama-server
    return 0
  fi
  echo "Installing CUDA llama-server once into ${BIN_DIR}..." >&2
  # Use v4 binary's built-in auto-installer once, then reuse the cached binary forever.
  local installer="${BIN_DIR}/aw-bench-v4"
  [[ -x "$installer" ]] || installer="${BIN_DIR}/aw-bench-${VERSIONS[-1]}"
  "$installer" --eval --eval-dataset "$DATASET_PATH" --cache-dir "$BIN_DIR" \
    --base-url "" --model-path "/nonexistent-bootstrap.gguf" >/dev/null 2>&1 || true
  if [[ -x "${BIN_DIR}/llama-server" ]]; then
    echo "${BIN_DIR}/llama-server"
    return 0
  fi
  echo "error: failed to install llama-server into ${BIN_DIR}" >&2
  exit 1
}

wait_for_health() {
  local url="$1"
  local pid="$2"
  local tries=0
  while (( tries < 180 )); do
    if ! kill -0 "$pid" >/dev/null 2>&1; then
      echo "error: llama-server exited prematurely (pid ${pid})" >&2
      return 1
    fi
    if curl -fsS "${url}/health" >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
    tries=$((tries + 1))
  done
  echo "error: timed out waiting for llama-server at ${url}/health" >&2
  return 1
}

version_supports_explain() {
  local ver="$1"
  [[ "$ver" != "v1" && "$ver" != "v2" ]]
}

LLAMA_BIN="$(ensure_llama_server)"
SERVER_PID=""
cleanup() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" >/dev/null 2>&1; then
    kill "$SERVER_PID" >/dev/null 2>&1 || true
    wait "$SERVER_PID" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

configs_for_model() {
  local slug="$1"
  printf '%s|%s\n' "$BENCH_BATCH_SIZE" "$BENCH_CACHE_TYPE"
  if [[ "$BENCH_EXTRA_CONFIGS" == "1" && "$slug" == "qwen35-2b" ]]; then
    printf '12|q8_0\n'
    printf '16|q4_0\n'
  fi
}

TOTAL_CTX=$((BENCH_SLOTS * BENCH_CTX_PER_SLOT))
BASE_URL="http://127.0.0.1:${BENCH_PORT}"
FAILED=0

for entry in "${MODELS[@]}"; do
  IFS='|' read -r slug repo quant <<< "$entry"

  mapfile -t MODEL_CFGS < <(configs_for_model "$slug")
  for cfg in "${MODEL_CFGS[@]}"; do
    IFS='|' read -r batch_size cache_type <<< "$cfg"

    pending_cmds=()
    pending_labels=()
    for ver in "${VERSIONS[@]}"; do
      for run in $(seq 1 "$BENCH_RUNS"); do
        out_file="${RESULT_DIR}/eval-${ver}-${slug}-b${batch_size}-c${BENCH_CTX_PER_SLOT}-${cache_type}-run${run}.json"
        if [[ -s "$out_file" ]]; then
          echo "[skip] $(basename "$out_file")"
          continue
        fi
        cmd=(
          "${BIN_DIR}/aw-bench-${ver}"
          --engine llama-server
          --base-url "$BASE_URL"
          --model "${repo}:${quant}"
          --ctx "$BENCH_CTX_PER_SLOT"
          --batch-size "$batch_size"
          --cache-type "$cache_type"
          --flash-attn on
          --eval
          --eval-dataset "$DATASET_PATH"
          --eval-out "$out_file"
        )
        if version_supports_explain "$ver"; then
          cmd+=(--explain "${BENCH_EXPLAIN:-none}")
        fi
        pending_labels+=("${ver}|${slug}|b${batch_size}|${cache_type}|run${run}")
        pending_cmds+=("$(printf '%q ' "${cmd[@]}")")
      done
    done

    if (( ${#pending_cmds[@]} == 0 )); then
      echo "[done] All runs complete for ${slug} (b${batch_size}, ${cache_type})"
      continue
    fi

    drive_gguf="$(download_model_gguf "$slug" "$repo" "$quant")"
    local_gguf="${LOCAL_MODEL_DIR}/$(basename "$drive_gguf")"
    if [[ ! -s "$local_gguf" ]]; then
      echo "[copy] ${drive_gguf} -> ${local_gguf}"
      cp "$drive_gguf" "$local_gguf"
    fi

    echo "[server] ${slug} | slots=${BENCH_SLOTS} | ctx/slot=${BENCH_CTX_PER_SLOT} (total=${TOTAL_CTX}) | kv=${cache_type}"
    "$LLAMA_BIN" \
      -m "$local_gguf" \
      --no-mmproj \
      -np "$BENCH_SLOTS" \
      -c "$TOTAL_CTX" \
      -ngl 99 \
      -fa on \
      -ctk "$cache_type" \
      -ctv "$cache_type" \
      --host 127.0.0.1 \
      --port "$BENCH_PORT" \
      >"${LOCAL_MODEL_DIR}/llama-server-${slug}-${cache_type}.log" 2>&1 &
    SERVER_PID=$!

    wait_for_health "$BASE_URL" "$SERVER_PID"

    echo "[sweep] Running ${#pending_cmds[@]} pending jobs (max ${BENCH_SLOTS} parallel)..."
    active=0
    pids=()
    for i in "${!pending_cmds[@]}"; do
      label="${pending_labels[$i]}"
      cmd_str="${pending_cmds[$i]}"
      (
        echo "  [start] ${label}"
        if eval "$cmd_str" >/dev/null 2>&1; then
          echo "  [ok]    ${label}"
        else
          echo "  [fail]  ${label}" >&2
          exit 1
        fi
      ) &
      pids+=("$!")
      active=$((active + 1))

      if (( active >= BENCH_SLOTS )); then
        if ! wait -n; then
          FAILED=$((FAILED + 1))
        fi
        active=$((active - 1))
      fi
    done

    while (( active > 0 )); do
      if ! wait -n; then
        FAILED=$((FAILED + 1))
      fi
      active=$((active - 1))
    done

    kill "$SERVER_PID" >/dev/null 2>&1 || true
    wait "$SERVER_PID" >/dev/null 2>&1 || true
    SERVER_PID=""
  done

  # Free local SSD space before the next model.
  rm -f "${LOCAL_MODEL_DIR}"/*.gguf
done

if (( FAILED > 0 )); then
  echo "Completed with ${FAILED} failed run(s). Re-run the script to resume only missing outputs." >&2
  exit 1
fi

echo "All benchmark runs completed successfully! Results saved in ${RESULT_DIR}."
