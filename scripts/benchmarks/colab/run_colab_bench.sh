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
LOCAL_MODEL_DIR="${BENCH_LOCAL_MODEL_DIR:-$([[ -d /content ]] && echo /content/aw-models || echo /tmp/aw-models)}"
LOCAL_BIN_DIR="${BENCH_LOCAL_BIN_DIR:-$([[ -d /content ]] && echo /content/aw-bench-bin || echo /tmp/aw-bench-bin)}"
LOCAL_LLAMA_DIR="${BENCH_LOCAL_LLAMA_DIR:-$([[ -d /content ]] && echo /content/aw-llama-bin || echo /tmp/aw-llama-bin)}"
DATASET_PATH="${BENCH_DATASET_PATH:-${REPO_ROOT}/testdata/benchmark_dataset.json}"

BENCH_RUNS="${BENCH_RUNS:-5}"
BENCH_SLOTS="${BENCH_SLOTS:-12}"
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
ALL_MODELS=(
  "qwen35-4b|unsloth/Qwen3.5-4B-GGUF|Q4_K_M"
  "qwen35-2b|unsloth/Qwen3.5-2B-GGUF|Q4_K_M"
  "granite-4.2-3b|ibm-granite/granite-4.2-3b-GGUF|Q4_K_M"
  "phi-4-mini|unsloth/Phi-4-mini-instruct-GGUF|Q4_K_M"
)

MODELS=()
if [[ -n "${BENCH_MODELS:-}" ]]; then
  # Comma- or space-separated subset of slugs (e.g. "qwen35-4b,qwen35-2b" for 2x T4 sharding).
  read -r -a FILTER_ARR <<< "${BENCH_MODELS//,/ }"
  for entry in "${ALL_MODELS[@]}"; do
    IFS='|' read -r s _ _ <<< "$entry"
    for want in "${FILTER_ARR[@]}"; do
      if [[ "$s" == "$want" ]]; then
        MODELS+=("$entry")
        break
      fi
    done
  done
  if (( ${#MODELS[@]} == 0 )); then
    echo "error: BENCH_MODELS='${BENCH_MODELS}' matched no known model slugs" >&2
    exit 1
  fi
else
  MODELS=("${ALL_MODELS[@]}")
fi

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

# Copy pre-built Go version binaries from cache/Drive FUSE to local SSD so +x always works.
mkdir -p "$LOCAL_BIN_DIR"
for ver in "${VERSIONS[@]}"; do
  src_bin="${BIN_DIR}/aw-bench-${ver}"
  dst_bin="${LOCAL_BIN_DIR}/aw-bench-${ver}"
  if [[ ! -f "$src_bin" ]]; then
    echo "error: missing ${src_bin}; run scripts/benchmarks/colab/build_versions.sh first." >&2
    exit 1
  fi
  cp -f "$src_bin" "$dst_bin"
  chmod +x "$dst_bin"
done

ensure_llama_server() {
  local local_llama_dir="$LOCAL_LLAMA_DIR"
  local host_cuda=""
  host_cuda="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: \([0-9]*\)\..*/\1/p' | head -n 1 || true)"
  if [[ -x "${local_llama_dir}/llama-server" ]]; then
    if ! ls "${local_llama_dir}"/libcudart.so.* >/dev/null 2>&1; then
      echo "[cuda] Missing cudart libs in ${local_llama_dir}, re-extracting..." >&2
      rm -rf "$local_llama_dir"
    elif [[ -z "$host_cuda" ]] || { [[ -f "${local_llama_dir}/.cuda-major" ]] && [[ "$(cat "${local_llama_dir}/.cuda-major")" == "$host_cuda" ]]; }; then
      echo "${local_llama_dir}/llama-server"
      return 0
    else
      echo "[cuda] Replacing cached llama-server in ${local_llama_dir} to match CUDA ${host_cuda}.x..." >&2
      rm -rf "$local_llama_dir"
    fi
  fi
  if command -v llama-server >/dev/null 2>&1; then
    command -v llama-server
    return 0
  fi
  if [[ -x "${BIN_DIR}/llama-server" ]]; then
    echo "${BIN_DIR}/llama-server"
    return 0
  fi

  echo "Installing CUDA llama-server (cached archives in ${BIN_DIR}, extracted to ${local_llama_dir})..." >&2
  mkdir -p "$local_llama_dir"

  local bin_path
  if ! bin_path="$(python3 - "$BIN_DIR" "$local_llama_dir" <<'PY'
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

cache_dir = Path(sys.argv[1])
extract_dir = Path(sys.argv[2])
cache_dir.mkdir(parents=True, exist_ok=True)
extract_dir.mkdir(parents=True, exist_ok=True)

# Detect host CUDA major version from nvidia-smi (e.g. "13" for CUDA 13.0).
wanted_cuda = ""
try:
    smi = subprocess.check_output(["nvidia-smi"], text=True, stderr=subprocess.DEVNULL)
    m = re.search(r"CUDA Version:\s*(\d+)\.", smi)
    if m:
        wanted_cuda = m.group(1)
        sys.stderr.write(f"[cuda] detected host CUDA {wanted_cuda}.x\n")
except Exception:
    pass

def pick_asset(assets):
    best_score = -1
    best = None
    for a in assets:
        name = a["name"].lower()
        if not name.endswith((".tar.gz", ".tgz", ".zip")):
            continue
        if name.startswith("cudart-"):
            continue
        if "linux" not in name and "ubuntu" not in name:
            continue
        if "x64" not in name and "x86_64" not in name:
            continue
        if any(x in name for x in ("arm64", "aarch64", "rocm", "sycl", "opencl", "musa", "cann", "kompute")):
            continue
        is_cuda = "cuda" in name
        if not is_cuda:
            continue
        if wanted_cuda and wanted_cuda in name:
            score = 120
        elif "13" in name:
            score = 100
        elif "12" in name:
            score = 90
        else:
            score = 80
        if name.endswith((".tar.gz", ".tgz")):
            score += 5
        if score > best_score:
            best_score = score
            best = a
    return best

def extract_archive(archive_path: Path, dest: Path):
    name = archive_path.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive_path) as zf:
            zf.extractall(dest)
    else:
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(dest, filter="data")
    # Flatten any nested subdirectories (covers both llama-server and cudart-only archives).
    for found in list(dest.rglob("*")):
        if found.parent != dest and (found.is_file() or found.is_symlink()):
            target = dest / found.name
            if target.exists() or target.is_symlink():
                if target.is_dir() and not target.is_symlink():
                    shutil.rmtree(target)
                else:
                    target.unlink()
            shutil.move(str(found), str(target))

def download(url: str, dest: Path, headers: dict):
    if dest.exists() and dest.stat().st_size > 0:
        sys.stderr.write(f"[cache] {dest.name}\n")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    sys.stderr.write(f"[download] {dest.name}...\n")
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out)
    tmp.replace(dest)

headers = {
    "Accept": "application/vnd.github+json",
    "User-Agent": "aw-smart-classifier",
}
gh_token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
if gh_token:
    headers["Authorization"] = f"Bearer {gh_token}"

# Reuse cached cuda-12.8 / cuda-* archives on Drive (nvidia driver 580+ is backward compatible).
cached_main = sorted(
    p for p in cache_dir.iterdir()
    if p.is_file() and "llama-" in p.name.lower() and "cuda" in p.name.lower()
    and not p.name.lower().startswith("cudart-")
    and p.name.lower().endswith((".tar.gz", ".tgz", ".zip"))
)
cached_cudart = sorted(
    p for p in cache_dir.iterdir()
    if p.is_file() and p.name.lower().startswith("cudart-")
    and p.name.lower().endswith((".tar.gz", ".tgz", ".zip"))
)

if cached_main:
    extract_archive(cached_main[-1], extract_dir)
    if cached_cudart:
        extract_archive(cached_cudart[-1], extract_dir)
else:
    api_url = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"
    try:
        req = urllib.request.Request(api_url, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as resp:
            releases = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:300]
        sys.stderr.write(f"error: GitHub releases API returned HTTP {e.code}: {body}\n")
        if e.code == 403:
            sys.stderr.write("hint: Colab shared IPs can hit GitHub's 60 req/hr limit; add a read-only GH_TOKEN in Colab Secrets.\n")
        sys.exit(1)

    asset = None
    rel_assets = []
    for rel in releases:
        a = pick_asset(rel.get("assets", []))
        if a:
            asset = a
            rel_assets = rel.get("assets", [])
            break
    if not asset:
        sys.stderr.write("error: no compatible CUDA Linux x64 llama-server release found.\n")
        sys.exit(1)

    main_archive = cache_dir / asset["name"]
    download(asset["browser_download_url"], main_archive, {"User-Agent": "aw-smart-classifier"})
    extract_archive(main_archive, extract_dir)

    cudart_name = "cudart-" + asset["name"]
    for a in rel_assets:
        if a["name"] == cudart_name:
            cudart_archive = cache_dir / a["name"]
            download(a["browser_download_url"], cudart_archive, {"User-Agent": "aw-smart-classifier"})
            extract_archive(cudart_archive, extract_dir)
            break

llama_bin = extract_dir / "llama-server"
if not llama_bin.exists():
    sys.stderr.write(f"error: llama-server missing after extracting into {extract_dir}\n")
    sys.exit(1)

llama_bin.chmod(llama_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
if wanted_cuda:
    (extract_dir / ".cuda-major").write_text(wanted_cuda + "\n", encoding="utf-8")
print(llama_bin)
PY
  )"; then
    echo "error: failed to install llama-server (see error above)" >&2
    exit 1
  fi
  echo "$bin_path"
}

wait_for_health() {
  local url="$1"
  local pid="$2"
  local log_file="${3:-}"
  local tries=0
  while (( tries < 180 )); do
    if ! kill -0 "$pid" >/dev/null 2>&1; then
      echo "error: llama-server exited prematurely (pid ${pid})" >&2
      if [[ -n "$log_file" && -f "$log_file" ]]; then
        tail -n 30 "$log_file" | sed 's/^/    | /' >&2
      fi
      return 1
    fi
    if curl -fsS "${url}/health" >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
    tries=$((tries + 1))
  done
  echo "error: timed out waiting for llama-server at ${url}/health" >&2
  if [[ -n "$log_file" && -f "$log_file" ]]; then
    tail -n 30 "$log_file" | sed 's/^/    | /' >&2
  fi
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
          "${LOCAL_BIN_DIR}/aw-bench-${ver}"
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
    drive_size="$(stat -c%s "$drive_gguf")"
    local_size=0
    [[ -f "$local_gguf" ]] && local_size="$(stat -c%s "$local_gguf")"
    if [[ "$local_size" -ne "$drive_size" ]]; then
      echo "[copy] ${drive_gguf} (${drive_size} bytes) -> ${local_gguf}"
      rm -f "$local_gguf" "${local_gguf}.part"
      cp "$drive_gguf" "${local_gguf}.part"
      mv -f "${local_gguf}.part" "$local_gguf"
    fi

    server_log="${LOCAL_MODEL_DIR}/llama-server-${slug}-${cache_type}.log"
    echo "[server] ${slug} | slots=${BENCH_SLOTS} | ctx/slot=${BENCH_CTX_PER_SLOT} (total=${TOTAL_CTX}) | kv=${cache_type}"
    LLAMA_LIB_DIR="$(dirname "$LLAMA_BIN")"
    LD_LIBRARY_PATH="${LLAMA_LIB_DIR}:${LD_LIBRARY_PATH:-}" "$LLAMA_BIN" \
      -m "$local_gguf" \
      --no-mmproj \
      -np "$BENCH_SLOTS" \
      -c "$TOTAL_CTX" \
      --kv-unified \
      -ngl 99 \
      -fa on \
      -ctk "$cache_type" \
      -ctv "$cache_type" \
      --host 127.0.0.1 \
      --port "$BENCH_PORT" \
      >"$server_log" 2>&1 &
    SERVER_PID=$!

    wait_for_health "$BASE_URL" "$SERVER_PID" "$server_log"

    # Fail fast if llama-server silently fell back to CPU instead of using the GPU.
    gpu_mem_mib="$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits 2>/dev/null | awk '{s+=$1} END {print s+0}')"
    if [[ "${gpu_mem_mib:-0}" -lt 100 ]]; then
      echo "error: llama-server is using only ${gpu_mem_mib:-0} MiB VRAM (likely CPU fallback!). Aborting." >&2
      echo "  llama-server --list-devices:" >&2
      LD_LIBRARY_PATH="${LLAMA_LIB_DIR}:${LD_LIBRARY_PATH:-}" "$LLAMA_BIN" --list-devices 2>&1 | sed 's/^/    | /' >&2 || true
      if [[ -f "${LLAMA_LIB_DIR}/libggml-cuda.so" ]]; then
        echo "  missing libs for libggml-cuda.so:" >&2
        LD_LIBRARY_PATH="${LLAMA_LIB_DIR}:${LD_LIBRARY_PATH:-}" ldd "${LLAMA_LIB_DIR}/libggml-cuda.so" 2>&1 | grep "not found" | sed 's/^/    | /' >&2 || true
      fi
      tail -n 30 "$server_log" | sed 's/^/    | /' >&2 || true
      exit 1
    fi
    echo "[gpu ok] llama-server using ${gpu_mem_mib} MiB VRAM on GPU"

    echo "[sweep] Running ${#pending_cmds[@]} pending jobs (max ${BENCH_SLOTS} parallel)..."
    active=0
    pids=()
    for i in "${!pending_cmds[@]}"; do
      label="${pending_labels[$i]}"
      cmd_str="${pending_cmds[$i]}"
      job_log="${LOCAL_MODEL_DIR}/job-$(echo "$label" | tr '|' '_').log"
      (
        echo "  [start] ${label}"
        if eval "$cmd_str" >"$job_log" 2>&1; then
          echo "  [ok]    ${label}"
          rm -f "$job_log"
        else
          echo "  [fail]  ${label}" >&2
          tail -n 20 "$job_log" | sed 's/^/    | /' >&2
          exit 1
        fi
      ) &
      pids+=("$!")
      active=$((active + 1))

      if (( active >= BENCH_SLOTS )); then
        if ! wait -n; then
          FAILED=$((FAILED + 1))
          echo "error: stopping early after failure to avoid wasting GPU compute units." >&2
          break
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
    if (( FAILED > 0 )); then
      echo "error: aborting remaining models after failure (see error log above)." >&2
      exit 1
    fi
  done

  # Free local SSD space before the next model.
  rm -f "${LOCAL_MODEL_DIR}"/*.gguf
done

if (( FAILED > 0 )); then
  echo "Completed with ${FAILED} failed run(s). Re-run the script to resume only missing outputs." >&2
  exit 1
fi

echo "All benchmark runs completed successfully! Results saved in ${RESULT_DIR}."
