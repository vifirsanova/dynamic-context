#!/usr/bin/env python3
"""Assert the Qwen3-4B fixed-B GPU smoke's mechanical invariants."""
import csv
import json
import sys
from pathlib import Path


def fail(message: str) -> None:
    raise SystemExit("Qwen3 fixed-B smoke verification failed: " + message)


def select_result_root(output: Path) -> Path:
    # run.sh passes the exact identity directory printed by kv-study. For
    # interactive use, accept the parent output directory and choose its most
    # recently completed identity; older completed identities are kept for
    # reproducibility and must not make a fresh smoke unverifiable.
    if (output / "COMPLETE.json").is_file():
        return output
    complete_files = sorted(
        output.glob("*/COMPLETE.json"),
        key=lambda path: (path.stat().st_mtime_ns, str(path)),
    )
    if not complete_files:
        fail(f"no COMPLETE.json found under {output}")
    selected = complete_files[-1]
    if len(complete_files) > 1:
        print(
            f"Found {len(complete_files)} completed smoke identities; verifying newest: {selected.parent}",
            file=sys.stderr,
        )
    return selected.parent


def main() -> int:
    output = Path(sys.argv[1] if len(sys.argv) > 1 else "study-results-fixedB-qwen3-4b-gpu-smoke")
    root = select_result_root(output)
    complete = json.loads((root / "COMPLETE.json").read_text(encoding="utf-8"))
    if complete.get("status") != "complete":
        fail("COMPLETE.json does not say status=complete")
    if not complete.get("study_process_peak_rss_kib"):
        fail("study-process VmHWM was not recorded")

    expected = {0: (1024, True), 1: (8192, False)}
    found = {index: 0 for index in expected}
    for checkpoint_path in root.glob("raw/model-0/condition-*/*.checkpoint.json"):
        condition_index = int(checkpoint_path.parent.name.split("-")[-1])
        if condition_index not in expected:
            continue
        payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))["payload"]
        result = payload["result"]
        capacity, should_evict = expected[condition_index]
        treatment = result["ablated"]
        if treatment["kv_capacity_tokens"] != capacity:
            fail(f"condition {condition_index}: reported B={treatment['kv_capacity_tokens']}, expected {capacity}")
        if treatment["allocated_kv_cells"] != capacity:
            fail(f"condition {condition_index}: physical cells do not equal B")
        if treatment["peak_live_kv_entries"] > capacity:
            fail(f"condition {condition_index}: transient/live KV exceeded B")
        if should_evict and treatment["eviction_count"] <= 0:
            fail(f"condition {condition_index}: long prompt did not exercise slot reuse")
        if not should_evict and treatment["eviction_count"] != 0:
            fail(f"condition {condition_index}: full-capacity control unexpectedly evicted")
        if treatment["device_allocated_kv_bytes"] <= 0:
            fail(f"condition {condition_index}: KV was not allocated on a CUDA device")
        if should_evict is False:
            delta = abs(result["baseline"]["mean_nll"] - treatment["mean_nll"])
            if delta > 1e-4:
                fail(f"full-capacity control differs from full cache by {delta}")
        rss = payload["measurement"].get("worker_request_peak_rss_kib")
        if not rss or rss <= 0:
            fail(f"condition {condition_index}: per-request worker VmHWM is missing")
        found[condition_index] += 1
    if any(count != 2 for count in found.values()):
        fail(f"expected two per-example checkpoints for both conditions, found {found}")

    gate_file = root / "capacity-gates.csv"
    with gate_file.open(newline="", encoding="utf-8") as source:
        gates = list(csv.DictReader(source))
    full_control = [row for row in gates if row["condition"] == "streaming-sink4-B8192-control"]
    if len(full_control) != 1 or full_control[0]["gate"] != "pass":
        fail("B=8192 no-eviction full-capacity control did not pass its zero-margin gate")

    measurements = root / "measurements.csv"
    with measurements.open(newline="", encoding="utf-8") as source:
        columns = next(csv.reader(source))
    if "worker_request_peak_rss_kib" not in columns:
        fail("measurements.csv lacks resettable per-request worker RSS")
    print(f"Qwen3-4B fixed-B CUDA smoke checks passed: {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
