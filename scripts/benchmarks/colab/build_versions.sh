#!/usr/bin/env bash
set -euo pipefail

# CPU-safe version builder for aw-smart-classifier benchmarks.
# Compiles each benchmark version commit into $BENCH_DRIVE_DIR/bin/aw-bench-<version>
# using temporary git worktrees so the main working tree stays untouched.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
BENCH_DRIVE_DIR="${BENCH_DRIVE_DIR:-/content/drive/MyDrive/aw-bench}"
BIN_DIR="${BENCH_DRIVE_DIR}/bin"
WORKTREE_ROOT="${TMPDIR:-/tmp}/aw-bench-worktrees"

DEFAULT_VERSIONS=(
  "v1:7fe54c3"
  "v2:48db609"
  "v3:3325f8e"
  "v4:e0e10fa"
)

VERSIONS=("${DEFAULT_VERSIONS[@]}")
if [[ -n "${BENCH_EXTRA_VERSIONS:-}" ]]; then
  # Space- or comma-separated list, e.g. "v5:<sha>"
  read -r -a EXTRA_ARR <<< "${BENCH_EXTRA_VERSIONS//,/ }"
  for entry in "${EXTRA_ARR[@]}"; do
    [[ -n "$entry" ]] && VERSIONS+=("$entry")
  done
fi

mkdir -p "$BIN_DIR" "$WORKTREE_ROOT"

cleanup() {
  for dir in "$WORKTREE_ROOT"/*; do
    if [[ -d "$dir" ]]; then
      git -C "$REPO_ROOT" worktree remove --force "$dir" >/dev/null 2>&1 || rm -rf "$dir"
    fi
  done
  git -C "$REPO_ROOT" worktree prune >/dev/null 2>&1 || true
}
trap cleanup EXIT

for spec in "${VERSIONS[@]}"; do
  ver="${spec%%:*}"
  sha="${spec#*:}"
  if [[ -z "$ver" || -z "$sha" || "$ver" == "$sha" ]]; then
    echo "error: invalid version spec '$spec' (expected <name>:<commit-sha>)" >&2
    exit 1
  fi

  out_bin="${BIN_DIR}/aw-bench-${ver}"
  stamp_file="${BIN_DIR}/.aw-bench-${ver}.sha"
  resolved_sha="$(git -C "$REPO_ROOT" rev-parse --short "$sha")"

  if [[ -x "$out_bin" && -f "$stamp_file" && "$(cat "$stamp_file")" == "$resolved_sha" ]]; then
    echo "[skip] ${ver} (${resolved_sha}) already built at ${out_bin}"
    continue
  fi

  wt_dir="${WORKTREE_ROOT}/${ver}"
  if [[ -d "$wt_dir" ]]; then
    git -C "$REPO_ROOT" worktree remove --force "$wt_dir" >/dev/null 2>&1 || rm -rf "$wt_dir"
  fi

  echo "[build] ${ver} (${resolved_sha}) -> ${out_bin}"
  git -C "$REPO_ROOT" worktree add --detach "$wt_dir" "$resolved_sha" >/dev/null
  (
    cd "$wt_dir"
    CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -o "$out_bin" .
  )
  printf '%s\n' "$resolved_sha" > "$stamp_file"
  git -C "$REPO_ROOT" worktree remove --force "$wt_dir" >/dev/null 2>&1 || true
done

echo "Done. Built binaries in ${BIN_DIR}:"
ls -lh "${BIN_DIR}"/aw-bench-*
