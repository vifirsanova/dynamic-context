Fixed-B v1 / PG-19 complete source-and-data overlay

This archive overlays the current source working tree and every PG-19 input
needed for the fixed-B primary onto an EXISTING llama-dynamic-context checkout.
Archive members are repository-root-relative. The archive intentionally omits
.git/, models/, validation_models/, build directories, virtual environments,
old study-result folders, logs/, and observed_results/. Existing copies of all
of those stay untouched when extracting. In particular, the pinned Qwen3-4B
GGUF is not inside the archive and will not be overwritten.

Extract into the existing repository, apply the tracked source deletions in
this snapshot (historical observed_results are explicitly preserved), then
verify all packaged files:
  tar -xzf fixedB-primary-pg19-overlay-v3.tar.gz -C /path/to/llama-dynamic-context
  bash /path/to/llama-dynamic-context/.pg19-fixedB-bundle/APPLY_OVERLAY.sh
  (cd /path/to/llama-dynamic-context && sha256sum -c .pg19-fixedB-bundle/SHA256SUMS.txt)

Included PG-19 source/data and preparation tools:
  data/pg19-test-00000-of-00001-29a571947c0b5ccc.parquet
  data/pg19-test-books.jsonl
  data/pg19-upstream-verification.json
  data/pg19-qwen3-4b-c65536.jsonl (+ schema-v2 manifest)
  kv_ablation/prepare_pg19_books.py
  kv_ablation/verify_pg19_upstream.py
  kv_ablation/pg19_prepare.cpp
  kv_ablation/verify_pg19_prepared.py
  kv_ablation/experiment-fixedB-primary-qwen3-4b-pg19.toml
  kv_ablation/experiment-fixedB-qwen3-4b-gpu-smoke.toml

The root ./run.sh orchestrates source downloads/extraction, incremental CUDA
build, smoke, primary preflight, and the resumable full run:
  ./run.sh help
  ./run.sh data       # fetch/verify PG-19 source; only download missing files
  ./run.sh build
  ./run.sh prepare    # build + model/data/window preparation and validation
  ./run.sh smoke
  ./run.sh preflight  # rerun smoke + fresh primary preflight; no primary inference
  ./run.sh all        # guarded preflight chain, then full primary campaign

This revision fixes the short-fallback preflight case without changing the
prepared dataset, fallback formula, B grid, or primary parameters. Some
short-book windows intentionally start with a one-token prompt; fixed-budget
online mode now accepts these because its protected prefix is accumulated as
scored target tokens stream in. The stricter prompt-length rule remains for
postfill ablation. `kv-study --preflight` always refreshes its report so an old
cached failure cannot hide the updated check. Smoke identities are retained
under separate hash-named folders; the launcher now passes the exact current
`Results:` path to the smoke verifier, so earlier `COMPLETE.json` files do not
cause a false failure. After applying the overlay, run `./run.sh preflight`
only; do not use `./run.sh all` until that fresh target preflight succeeds.

Valid pinned model/data files are reused; a missing model is downloaded, and an
existing file with a wrong SHA stops rather than being silently replaced.
WikiText-2 and SST-2 archives in other checkouts are legacy pilot inputs and are
not used or changed by this PG-19 primary.

Current identities:
  prepared JSONL: 8cad2fc72eda32a9144a7e4c6ff389fe32238a2759f64050ceaa387e36780002
  manifest:       83f670a09afc4705fdad53b8c705785f74e51687d8027968016b888cbd3d2e7b
  source books:   d9c48afd900616104337272e8070329c7c75af58078d46bad138d71d7e2d9833
  model SHA:      3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597
