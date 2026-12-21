#!/usr/bin/env bash
set -euo pipefail
BUNDLE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$BUNDLE_DIR/.." && pwd)"
LIST="$BUNDLE_DIR/DELETE_PATHS.txt"
[[ -f "$ROOT/CMakeLists.txt" && -f "$LIST" ]] || { echo "Not at a llama.cpp repository root or missing deletion list" >&2; exit 2; }
while IFS= read -r rel || [[ -n "$rel" ]]; do
  [[ -z "$rel" || "$rel" == \#* ]] && continue
  case "$rel" in
    /*|../*|*/../*|*/..|.git|.git/*|models|models/*|validation_models|validation_models/*|observed_results|observed_results/*)
      echo "Refusing unsafe/forbidden path from deletion list: $rel" >&2; exit 3 ;;
  esac
  if [[ -f "$ROOT/$rel" || -L "$ROOT/$rel" ]]; then rm -f -- "$ROOT/$rel"; fi
done < "$LIST"
printf 'Overlay source cleanup applied. Existing .git/, model/build directories, logs, and result stores were not touched.\n'
