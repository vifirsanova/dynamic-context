#!/usr/bin/env bash
# Fixed-B v1 / PG-19 run orchestrator.
# The full path is explicit (`./run.sh all`) so a bare invocation never starts
# the expensive primary campaign by accident. Existing contextlab launcher
# functionality remains available as `./run.sh contextlab [args...]`.
set -Eeuo pipefail
IFS=$'\n\t'

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$ROOT"
ACTION="${1:-help}"
if (($#)); then shift; fi

BUILD_DIR="${BUILD_DIR:-$ROOT/build-cuda}"
if [[ "$BUILD_DIR" != /* ]]; then BUILD_DIR="$ROOT/$BUILD_DIR"; fi
BUILD_JOBS="${BUILD_JOBS:-2}"
PYTHON="${PYTHON:-python3}"
PYARROW_PYTHON=""
LOG_DIR="${RUN_LOG_DIR:-$ROOT/logs/fixedb-pg19}"

PARQUET="$ROOT/data/pg19-test-00000-of-00001-29a571947c0b5ccc.parquet"
RAW_BOOKS="$ROOT/data/pg19-test-books.jsonl"
UPSTREAM_REPORT="$ROOT/data/pg19-upstream-verification.json"
PREPARED="$ROOT/data/pg19-qwen3-4b-c65536.jsonl"
MANIFEST="$PREPARED.manifest.json"
MODEL="$ROOT/models/qwen3-4b-instruct-2507-q4_k_m.gguf"

PARQUET_SHA="9aae5ddf035760257458cff08d2575d78a15f84eff867af7a87eff0681b01bfc"
RAW_BOOKS_SHA="d9c48afd900616104337272e8070329c7c75af58078d46bad138d71d7e2d9833"
PREPARED_SHA="8cad2fc72eda32a9144a7e4c6ff389fe32238a2759f64050ceaa387e36780002"
MODEL_SHA="3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"
PARQUET_URL="https://huggingface.co/datasets/emozilla/pg19/resolve/b7bca68072ef1d86348f080bbda0996648d94315/data/test-00000-of-00001-29a571947c0b5ccc.parquet"
MODEL_URL="https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/18727206c51467496bfba014368bd0a30e97f411/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
SMOKE_CONFIG="$ROOT/kv_ablation/experiment-fixedB-qwen3-4b-gpu-smoke.toml"
PRIMARY_CONFIG="$ROOT/kv_ablation/experiment-fixedB-primary-qwen3-4b-pg19.toml"
SMOKE_OUT="$ROOT/study-results-fixedB-qwen3-4b-gpu-smoke"
PRIMARY_OUT="$ROOT/study-results-fixedB-primary-qwen3-4b-pg19"
SOURCE_VERIFIED=0
MODEL_VERIFIED=0

log() { printf '[fixedb] %s\n' "$*" >&2; }
die() { printf '[fixedb] ERROR: %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "Required command not found: $1"; }
sha_file() { sha256sum "$1" | awk '{print $1}'; }

run_logged() {
  local logfile="$1"; shift
  mkdir -p "$(dirname -- "$logfile")"
  log "Running: $*"
  "$@" 2>&1 | tee -a "$logfile"
}

check_base_tools() {
  need "$PYTHON"
  need curl
  need sha256sum
  mkdir -p "$ROOT/data" "$ROOT/models" "$LOG_DIR"
}

check_cuda_tools() {
  check_base_tools
  need cmake
  need ctest
  need nvcc
  need nvidia-smi
  need c++
  nvidia-smi -L
}

download_pinned() {
  local path="$1" url="$2" expected="$3" label="$4"
  local actual tmp
  mkdir -p "$(dirname -- "$path")"
  if [[ -f "$path" ]]; then
    actual="$(sha_file "$path")"
    if [[ "$actual" == "$expected" ]]; then
      log "$label already present with pinned SHA-256; skipping download."
      return 0
    fi
    die "$label exists but SHA-256 differs (got $actual). It was not overwritten; move it aside only if you intend a fresh download."
  fi
  tmp="$path.download-part"
  rm -f -- "$tmp"
  log "$label is absent; downloading the pinned file."
  if ! curl --fail --location --retry 4 --retry-delay 2 \
      --proto '=https' --proto-redir '=https' --output "$tmp" -- "$url"; then
    rm -f -- "$tmp"
    die "Download failed for $label."
  fi
  actual="$(sha_file "$tmp")"
  if [[ "$actual" != "$expected" ]]; then
    rm -f -- "$tmp"
    die "$label download SHA-256 mismatch: expected $expected, got $actual."
  fi
  mv -- "$tmp" "$path"
  log "$label downloaded and SHA-256 verified."
}

ensure_parquet() {
  download_pinned "$PARQUET" "$PARQUET_URL" "$PARQUET_SHA" "PG-19 test Parquet shard"
}

select_pyarrow_python() {
  if "$PYTHON" -c 'import pyarrow.parquet' >/dev/null 2>&1; then
    PYARROW_PYTHON="$PYTHON"
    return 0
  fi
  local venv="$ROOT/.venv-pg19"
  if [[ ! -x "$venv/bin/python" ]]; then
    log "Creating .venv-pg19 for the Parquet extractor."
    "$PYTHON" -m venv "$venv" || die "Could not create .venv-pg19; install Python venv support."
  fi
  if ! "$venv/bin/python" -c 'import pyarrow.parquet' >/dev/null 2>&1; then
    run_logged "$LOG_DIR/install-pyarrow.log" "$venv/bin/python" -m pip install pyarrow
  fi
  "$venv/bin/python" -c 'import pyarrow.parquet' >/dev/null 2>&1 || die "pyarrow is still unavailable in .venv-pg19."
  PYARROW_PYTHON="$venv/bin/python"
}

ensure_raw_books() {
  local actual pyarrow_python
  if [[ -f "$RAW_BOOKS" ]]; then
    actual="$(sha_file "$RAW_BOOKS")"
    if [[ "$actual" == "$RAW_BOOKS_SHA" ]]; then
      log "PG-19 one-book-per-line JSONL is present and hash-verified; skipping extraction."
      return 0
    fi
    log "Existing raw-book JSONL has a different hash; regenerating it from the pinned Parquet shard."
  else
    log "PG-19 raw-book JSONL is absent; extracting the pinned Parquet shard."
  fi
  ensure_parquet
  select_pyarrow_python
  pyarrow_python="$PYARROW_PYTHON"
  run_logged "$LOG_DIR/pg19-extract.log" "$pyarrow_python" \
    "$ROOT/kv_ablation/prepare_pg19_books.py" \
    --parquet "$PARQUET" --out "$RAW_BOOKS"
  actual="$(sha_file "$RAW_BOOKS")"
  [[ "$actual" == "$RAW_BOOKS_SHA" ]] || die "Extracted raw-book JSONL SHA mismatch: $actual"
}

upstream_report_is_valid() {
  "$PYTHON" - "$UPSTREAM_REPORT" "$RAW_BOOKS" "$RAW_BOOKS_SHA" "$PARQUET_SHA" <<'PY'
import hashlib, json, sys
from pathlib import Path
report_path, books_path, expected_books_sha, expected_parquet_sha = map(str, sys.argv[1:])
try:
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    actual_books_sha = hashlib.sha256(Path(books_path).read_bytes()).hexdigest()
except (OSError, json.JSONDecodeError):
    raise SystemExit(1)
checks = {
    "status": report.get("status") == "verified",
    "official_count": report.get("official_test_object_count") == 100,
    "mirror_count": report.get("mirror_book_count") == 100,
    "ids": report.get("matching_unique_ebook_ids") == 100,
    "texts": report.get("matching_texts_after_newline_normalization") == 100,
    "books_hash": report.get("raw_books_jsonl_sha256") == expected_books_sha == actual_books_sha,
    "parquet_hash": report.get("source_parquet_sha256") == expected_parquet_sha,
}
raise SystemExit(0 if all(checks.values()) else 1)
PY
}

ensure_upstream_report() {
  if [[ -f "$RAW_BOOKS" ]] && upstream_report_is_valid; then
    log "Official PG-19 100/100 provenance report matches the raw books; skipping re-download of GCS texts."
    return 0
  fi
  log "No matching 100/100 upstream-verification report; comparing the books to official GCS objects."
  run_logged "$LOG_DIR/pg19-upstream-verification.log" "$PYTHON" \
    "$ROOT/kv_ablation/verify_pg19_upstream.py" \
    --books "$RAW_BOOKS" --out "$UPSTREAM_REPORT" --workers 8
  upstream_report_is_valid || die "PG-19 upstream report did not verify 100/100 IDs and texts."
}

ensure_dataset_source() {
  if [[ "$SOURCE_VERIFIED" == 1 ]]; then return 0; fi
  check_base_tools
  ensure_raw_books
  ensure_upstream_report
  SOURCE_VERIFIED=1
}

ensure_model() {
  if [[ "$MODEL_VERIFIED" == 1 ]]; then return 0; fi
  download_pinned "$MODEL" "$MODEL_URL" "$MODEL_SHA" "Qwen3-4B-Instruct-2507 Q4_K_M GGUF"
  MODEL_VERIFIED=1
}

verify_prepared_dataset() {
  local actual
  actual="$(sha_file "$PREPARED")"
  if [[ "$actual" != "$PREPARED_SHA" ]]; then
    log "Prepared JSONL SHA is not the pinned primary input (expected $PREPARED_SHA, got $actual)."
    return 1
  fi
  local args=(
    "$ROOT/kv_ablation/verify_pg19_prepared.py"
    --prepared "$PREPARED"
    --manifest "$MANIFEST"
    --source-books "$RAW_BOOKS"
    --allow-path-relocation
  )
  "$PYTHON" "${args[@]}"
}

ensure_prepared_dataset() {
  [[ -x "$BUILD_DIR/bin/kv-pg19-prepare" ]] || die "Missing $BUILD_DIR/bin/kv-pg19-prepare; run ./run.sh build first."
  ensure_dataset_source
  ensure_model
  if [[ -f "$PREPARED" && -f "$MANIFEST" ]]; then
    if verify_prepared_dataset; then
      log "Prepared PG-19 windows are verified; skipping tokenization."
      return 0
    fi
    log "Prepared JSONL/manifest failed verification; regenerating windows from verified books."
  fi
  run_logged "$LOG_DIR/pg19-tokenization.log" "$BUILD_DIR/bin/kv-pg19-prepare" \
    "$RAW_BOOKS" "$MODEL" "$PREPARED" 65536 49152 16384
  verify_prepared_dataset || die "Prepared PG-19 output failed post-generation validation."
  [[ "$(sha_file "$PREPARED")" == "$PREPARED_SHA" ]] || die "Prepared JSONL SHA differs from the pinned current output. Inspect the manifest before launch."
  log "PG-19 prepared input is ready: 100 clusters, 376 windows."
}

ensure_cuda_build() {
  check_cuda_tools
  mkdir -p "$BUILD_DIR"
  if [[ -f "$BUILD_DIR/CMakeCache.txt" ]]; then
    local cached_source
    cached_source="$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$BUILD_DIR/CMakeCache.txt" | head -n 1)"
    if [[ -n "$cached_source" && "$(cd -- "$cached_source" 2>/dev/null && pwd -P || printf '%s' "$cached_source")" != "$ROOT" ]]; then
      die "Existing $BUILD_DIR CMake cache belongs to '$cached_source', not '$ROOT'. Do not reuse it; choose a matching checkout/build directory. Models in models/ are untouched."
    fi
  fi
  run_logged "$LOG_DIR/cmake-configure.log" cmake -S "$ROOT" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DLLAMA_BUILD_COMMON=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=OFF \
    -DLLAMA_BUILD_TOOLS=OFF \
    -DKV_ABLATION_BUILD=ON \
    -DKV_ABLATION_TEST_MODEL:FILEPATH=
  run_logged "$LOG_DIR/cuda-build.log" cmake --build "$BUILD_DIR" \
    --target kv-ablation kv-study kv-pg19-prepare kv-ablation-tests kv-campaign \
    -j "$BUILD_JOBS"
  run_logged "$LOG_DIR/cuda-ctest.log" ctest --test-dir "$BUILD_DIR" \
    -R 'kv-ablation-policy|kv-study-analysis' --output-on-failure
  for exe in kv-ablation kv-study kv-pg19-prepare kv-campaign; do
    [[ -x "$BUILD_DIR/bin/$exe" ]] || die "Expected executable missing after build: $BUILD_DIR/bin/$exe"
  done
  log "CUDA Release targets and targeted CTests are ready."
}

run_qwen_smoke() {
  ensure_model
  run_logged "$LOG_DIR/qwen3-smoke-preflight.log" \
    "$BUILD_DIR/bin/kv-study" --preflight "$SMOKE_CONFIG"
  run_logged "$LOG_DIR/qwen3-smoke.log" \
    "$BUILD_DIR/bin/kv-study" "$SMOKE_CONFIG"
  local smoke_root
  if ! smoke_root="$("$PYTHON" - "$LOG_DIR/qwen3-smoke.log" "$SMOKE_OUT" <<'PY'
import sys
from pathlib import Path
log_path, expected_output = map(Path, sys.argv[1:])
text = log_path.read_text(encoding="utf-8", errors="replace")
prefix = 'Results: "'
roots = [line[len(prefix):-1] for line in text.splitlines()
         if line.startswith(prefix) and line.endswith('"')]
if not roots:
    raise SystemExit("Could not find kv-study Results path in the smoke log")
root = Path(roots[-1]).resolve()
if root.parent != expected_output.resolve():
    raise SystemExit(f"Smoke Results path is outside configured output directory: {root}")
if not (root / "COMPLETE.json").is_file():
    raise SystemExit(f"Smoke Results path has no COMPLETE.json: {root}")
print(root)
PY
)"; then
    die "Could not identify the current Qwen3 smoke result root."
  fi
  run_logged "$LOG_DIR/qwen3-smoke-verify.log" "$PYTHON" \
    "$ROOT/kv_ablation/verify_qwen3_smoke.py" "$smoke_root"
  log "Qwen3-4B CUDA smoke passed."
}

run_primary_preflight() {
  free -h || true
  nvidia-smi
  run_logged "$LOG_DIR/primary-preflight.log" \
    "$BUILD_DIR/bin/kv-study" --preflight "$PRIMARY_CONFIG"
  log "C=65,536 full-cache primary preflight passed; full inference has not started yet."
}

check_primary_complete() {
  "$PYTHON" - "$PRIMARY_OUT" <<'PY'
import csv, json, sys
from pathlib import Path
out = Path(sys.argv[1])
markers = list(out.rglob("COMPLETE.json"))
if not markers:
    raise SystemExit(f"No COMPLETE.json found under {out}")
marker = max(markers, key=lambda p: p.stat().st_mtime_ns)
root = marker.parent
complete = json.loads(marker.read_text(encoding="utf-8"))
if complete.get("status") != "complete":
    raise SystemExit(f"{marker}: status is not complete")
plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
checks = {
    "bootstrap_unit": plan.get("bootstrap_unit") == "cluster_id",
    "independent_clusters": plan.get("bootstrap_independent_units") == 100,
    "bootstrap_samples": plan.get("bootstrap_samples") == 100000,
    "conditions": len(plan.get("conditions", [])) == 12,
    "examples": len(plan.get("examples", [])) == 376,
    "quality_rule": plan.get("quality_gate", {}).get("decision_rule") == "paired_cluster_bootstrap_bonferroni_one_sided",
}
cluster_ids = {e.get("cluster_id") for e in plan.get("examples", []) if e.get("cluster_id")}
checks["example_clusters"] = len(cluster_ids) == 100
with (root / "capacity-gates.csv").open(newline="", encoding="utf-8") as f:
    checks["capacity_gates"] = len(list(csv.DictReader(f))) == 12
failed = [name for name, ok in checks.items() if not ok]
if failed:
    raise SystemExit(f"{marker}: COMPLETE exists, but primary acceptance checks failed: {failed}")
print(f"COMPLETE: {marker}")
print("Primary output validated: 376 examples, 100 clusters, 12 gates, 100,000 cluster-bootstrap resamples.")
PY
}

run_primary() {
  mkdir -p "$PRIMARY_OUT"
  run_logged "$PRIMARY_OUT/console.log" \
    "$BUILD_DIR/bin/kv-study" "$PRIMARY_CONFIG"
  check_primary_complete
}

prepare_all_inputs() {
  ensure_dataset_source
  ensure_model
  ensure_prepared_dataset
}

full_preflight_chain() {
  ensure_cuda_build
  prepare_all_inputs
  run_qwen_smoke
  run_primary_preflight
}

usage() {
  cat <<'TXT'
Fixed-B v1 / PG-19 run launcher

Primary commands (all paths are relative to this repository):
  ./run.sh data       Download/verify/extract the pinned PG-19 source books; reuse valid cached files.
  ./run.sh build      Configure/reuse build-cuda, build experiment targets, run targeted CTests.
  ./run.sh prepare    Build tools, prepare/verify PG-19 windows and verify/preserve the pinned model.
  ./run.sh smoke      Build targets, check model, run Qwen3-4B CUDA smoke + smoke verifier.
  ./run.sh preflight  Prepare inputs, rerun smoke, then run a fresh C=65,536 full-cache primary preflight; no primary inference.
  ./run.sh launch     Full guarded chain: prepare -> smoke -> primary preflight -> complete/resumable campaign.
  ./run.sh all        Alias for launch.

The model is not downloaded when the existing GGUF has the pinned SHA-256.
If a required file exists with the wrong hash, the script stops rather than
silently replacing it. PG-19 is the only dataset for this fixed-B primary;
WikiText-2 and SST-2 archives belong to legacy pilot configs and are untouched.

Other existing repository commands:
  ./run.sh contextlab [args...]          Forward to contextlab_cpp/run.sh
  ./run.sh verify-repo-update [args...]  Forward to tools/verify_repo_update.sh
  ./run.sh check-observed [args...]      Forward to tools/check_observed_longmem.sh
TXT
}

case "$ACTION" in
  -h|--help|help)
    usage
    ;;
  data)
    ensure_dataset_source
    ;;
  build)
    ensure_cuda_build
    ;;
  prepare)
    ensure_cuda_build
    prepare_all_inputs
    ;;
  smoke)
    ensure_cuda_build
    run_qwen_smoke
    ;;
  preflight)
    full_preflight_chain
    ;;
  launch|all)
    full_preflight_chain
    run_primary
    ;;
  contextlab|legacy)
    exec bash "$ROOT/contextlab_cpp/run.sh" "$@"
    ;;
  verify-repo-update)
    exec bash "$ROOT/tools/verify_repo_update.sh" "$@"
    ;;
  check-observed)
    exec bash "$ROOT/tools/check_observed_longmem.sh" "$@"
    ;;
  *)
    usage >&2
    die "Unknown action: $ACTION"
    ;;
esac
