#!/usr/bin/env python3
"""Validate the fixed-B PG-19 prepared JSONL and its schema-v2 manifest.

This checker is intentionally dependency-free. It checks the recorded hashes,
cluster coverage, token-array lengths, window geometry, fallback policy, and
manifest aggregates; it does not retokenize book text or run model inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

EXPECTED_MODEL_SHA256 = "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def check_int(value: Any, label: str, *, minimum: int = 0) -> int:
    require(type(value) is int and value >= minimum, f"{label} must be an integer >= {minimum}; got {value!r}")
    return value


def prompt_body(ids: list[int], bos: bool, eos: bool, label: str) -> list[int]:
    if bos:
        require(bool(ids), f"{label}: missing configured BOS")
        ids = ids[1:]
    if eos:
        require(bool(ids), f"{label}: missing configured EOS")
        ids = ids[:-1]
    return ids


def validate(args: argparse.Namespace) -> None:
    prepared_path = args.prepared.resolve()
    manifest_path = args.manifest.resolve()
    require(prepared_path.is_file(), f"prepared JSONL not found: {prepared_path}")
    require(manifest_path.is_file(), f"manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    require(manifest.get("schema_version") == 2, "expected manifest schema_version=2")
    if not args.allow_path_relocation:
        require(manifest.get("prepared_jsonl_path") == str(prepared_path),
                "manifest prepared_jsonl_path does not match the requested JSONL path; use --allow-path-relocation when moving a verified bundle")
    prepared_sha = sha256_file(prepared_path)
    require(manifest.get("prepared_jsonl_sha256") == prepared_sha,
            "prepared JSONL SHA-256 does not match manifest")

    context_cap = check_int(manifest.get("context_tokens"), "manifest.context_tokens", minimum=1)
    prompt_cap = check_int(manifest.get("prompt_tokens"), "manifest.prompt_tokens", minimum=1)
    target_cap = check_int(manifest.get("continuation_tokens"), "manifest.continuation_tokens", minimum=1)
    require((context_cap, prompt_cap, target_cap) ==
            (args.context_cap, args.prompt_cap, args.target_cap),
            f"configured caps differ: got {(context_cap, prompt_cap, target_cap)}, "
            f"expected {(args.context_cap, args.prompt_cap, args.target_cap)}")
    require(context_cap == prompt_cap + target_cap, "context cap must equal prompt cap + target cap")
    require(manifest.get("max_context_tokens") == context_cap, "max_context_tokens mismatch")
    require(manifest.get("max_prompt_tokens") == prompt_cap, "max_prompt_tokens mismatch")
    require(manifest.get("max_continuation_tokens") == target_cap, "max_continuation_tokens mismatch")

    bos = manifest.get("prompt_add_bos")
    eos = manifest.get("prompt_add_eos")
    require(type(bos) is bool and type(eos) is bool, "manifest BOS/EOS flags must be booleans")
    special_count = int(bos) + int(eos)
    body_prompt_cap = check_int(manifest.get("prompt_body_tokens_max"), "prompt_body_tokens_max", minimum=1)
    require(body_prompt_cap + special_count == prompt_cap, "prompt body cap plus configured specials must equal prompt cap")
    full_source_window = body_prompt_cap + target_cap
    require(manifest.get("tokenizer_model_sha256") == args.expected_model_sha256,
            "manifest tokenizer model SHA-256 is not the pinned Qwen3-4B GGUF SHA")

    if args.source_books:
        source_path = args.source_books.resolve()
        require(source_path.is_file(), f"source books JSONL not found: {source_path}")
        source_sha = sha256_file(source_path)
        require(manifest.get("source_books_sha256") == source_sha,
                "source books SHA-256 does not match manifest")
        if not args.allow_path_relocation:
            require(manifest.get("source_books_path") == str(source_path),
                    "manifest source_books_path does not match the requested source JSONL path; use --allow-path-relocation when moving a verified bundle")

    if args.model:
        model_path = args.model.resolve()
        require(model_path.is_file(), f"tokenizer model not found: {model_path}")
        model_sha = sha256_file(model_path)
        require(model_sha == args.expected_model_sha256, "local tokenizer model SHA-256 is not the pinned SHA")
        if not args.allow_path_relocation:
            require(manifest.get("tokenizer_model_path") == str(model_path),
                    "manifest tokenizer_model_path does not match the requested model path; use --allow-path-relocation when moving a verified bundle")

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_ids: set[str] = set()
    observed_prompt: list[int] = []
    observed_target: list[int] = []
    observed_context: list[int] = []
    source_total = 0
    scored_total = 0
    window_total = 0

    with prepared_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {prepared_path}:{line_number}: {exc}") from exc
            label = f"line {line_number}"
            book_id = row.get("book_id")
            cluster_id = row.get("cluster_id")
            require(isinstance(book_id, str) and book_id, f"{label}: missing book_id")
            require(cluster_id == book_id, f"{label}: cluster_id must equal book_id")
            record_id = row.get("id")
            require(isinstance(record_id, str) and record_id not in all_ids, f"{label}: missing/duplicate window id")
            all_ids.add(record_id)
            window_index = check_int(row.get("window_index"), f"{label}.window_index")
            require(record_id == f"{book_id}::window-{window_index}", f"{label}: id/window_index mismatch")

            prompt_ids = row.get("prompt_token_ids")
            target_ids = row.get("continuation_token_ids")
            require(isinstance(prompt_ids, list) and all(type(token) is int for token in prompt_ids),
                    f"{label}: prompt_token_ids must be an integer array")
            require(isinstance(target_ids, list) and all(type(token) is int for token in target_ids),
                    f"{label}: continuation_token_ids must be an integer array")
            prompt_count = len(prompt_ids)
            target_count = len(target_ids)
            body_count = check_int(row.get("window_prompt_body_token_count"), f"{label}.window_prompt_body_token_count", minimum=1)
            recorded_prompt = check_int(row.get("prompt_token_count"), f"{label}.prompt_token_count", minimum=1)
            recorded_target = check_int(row.get("continuation_token_count"), f"{label}.continuation_token_count", minimum=1)
            recorded_context = check_int(row.get("context_token_count"), f"{label}.context_token_count", minimum=1)
            source_count = check_int(row.get("source_token_count"), f"{label}.source_token_count", minimum=2)
            require((prompt_count, target_count) == (recorded_prompt, recorded_target), f"{label}: token array lengths differ from recorded lengths")
            require(recorded_prompt == body_count + special_count, f"{label}: prompt body/special-token count mismatch")
            require(recorded_context == prompt_count + target_count, f"{label}: context count differs from token arrays")
            require(row.get("context_cap_tokens") == context_cap, f"{label}: context cap differs from manifest")
            require(recorded_prompt <= prompt_cap, f"{label}: prompt exceeds cap")
            require(target_count <= target_cap, f"{label}: target exceeds cap")
            require(recorded_context <= context_cap, f"{label}: context exceeds cap")
            require(row.get("continuation_token_count") == target_count, f"{label}: target count mismatch")

            fallback = row.get("short_book_fallback")
            require(type(fallback) is bool, f"{label}: short_book_fallback must be boolean")
            require(fallback == (source_count < full_source_window), f"{label}: fallback flag does not match short/full-window policy")
            start = check_int(row.get("window_start_token_index"), f"{label}.window_start_token_index")
            body_ids = prompt_body(prompt_ids, bos, eos, label)
            require(len(body_ids) == body_count, f"{label}: prompt body token IDs disagree with body length")
            groups[book_id].append({
                "fallback": fallback,
                "window_index": window_index,
                "start": start,
                "source_count": source_count,
                "body_count": body_count,
                "prompt_count": prompt_count,
                "target_count": target_count,
                "context_count": recorded_context,
                "body_ids": body_ids,
                "target_ids": target_ids,
            })
            observed_prompt.append(prompt_count)
            observed_target.append(target_count)
            observed_context.append(recorded_context)
            source_total += source_count if window_index == 0 else 0
            scored_total += target_count
            window_total += 1

    require(bool(groups), "prepared JSONL contains no non-empty records")
    cluster_count = len(groups)
    require(cluster_count == args.expected_clusters,
            f"expected {args.expected_clusters} unique cluster_id values, found {cluster_count}")
    require(len(all_ids) == window_total, "duplicate window IDs found")

    book_manifest = manifest.get("books")
    require(isinstance(book_manifest, list), "manifest.books must be an array")
    manifest_books: dict[str, dict[str, Any]] = {}
    for book in book_manifest:
        require(isinstance(book, dict) and isinstance(book.get("book_id"), str), "invalid manifest book record")
        bid = book["book_id"]
        require(bid not in manifest_books, f"duplicate manifest book_id: {bid}")
        manifest_books[bid] = book
    require(set(manifest_books) == set(groups), "manifest book IDs and JSONL cluster IDs differ")

    full_books = full_windows = fallback_books = fallback_windows = 0
    unscored_prefix_total = unscored_suffix_total = 0
    for book_id, windows in groups.items():
        windows.sort(key=lambda item: item["window_index"])
        source_counts = {w["source_count"] for w in windows}
        fallback_flags = {w["fallback"] for w in windows}
        require(len(source_counts) == 1, f"{book_id}: inconsistent source token counts across windows")
        require(len(fallback_flags) == 1, f"{book_id}: mixed fallback/full-window flags")
        n = next(iter(source_counts))
        fallback = next(iter(fallback_flags))
        require([w["window_index"] for w in windows] == list(range(len(windows))),
                f"{book_id}: window indices are not contiguous from zero")
        book_entry = manifest_books[book_id]
        require(book_entry.get("source_token_count") == n, f"{book_id}: manifest source token count mismatch")
        require(book_entry.get("window_count") == len(windows), f"{book_id}: manifest window count mismatch")
        require(book_entry.get("short_book_fallback_used") is fallback,
                f"{book_id}: manifest fallback flag mismatch")

        if fallback:
            fallback_books += 1
            require(len(windows) == 1, f"{book_id}: short-book fallback must create exactly one window")
            w = windows[0]
            expected_target = min(target_cap, n - 1)
            expected_prompt_body = n - expected_target
            require(w["start"] == 0, f"{book_id}: fallback window must start at token zero")
            require(w["target_count"] == expected_target, f"{book_id}: fallback target length does not match min(target cap, n-1)")
            require(w["body_count"] == expected_prompt_body, f"{book_id}: fallback prompt body length does not equal n-target")
            require(w["body_count"] + w["target_count"] == n, f"{book_id}: fallback does not partition the source tokens")
            require(expected_prompt_body <= body_prompt_cap, f"{book_id}: fallback prompt body exceeds cap")
            prefix = expected_prompt_body
            suffix = 0
            fallback_windows += 1
        else:
            full_books += 1
            expected_starts = list(range(0, ((n - full_source_window) // target_cap) * target_cap + 1, target_cap))
            actual_starts = [w["start"] for w in windows]
            require(n >= full_source_window and actual_starts == expected_starts,
                    f"{book_id}: full-length window starts do not match the fixed stride")
            require(all(w["body_count"] == body_prompt_cap and w["target_count"] == target_cap for w in windows),
                    f"{book_id}: full-length window is not max prompt + max target")
            require(all(w["context_count"] == context_cap for w in windows), f"{book_id}: full window context differs from cap")
            for index, w in enumerate(windows):
                require(w["start"] + full_source_window <= n, f"{book_id}: full window extends beyond source tokens")
                target_start = w["start"] + w["body_count"]
                if index:
                    previous = windows[index - 1]
                    previous_target_end = previous["start"] + previous["body_count"] + previous["target_count"]
                    require(target_start == previous_target_end, f"{book_id}: scored target regions overlap or have a gap")
                    require(w["body_ids"][-target_cap:] == previous["target_ids"],
                            f"{book_id}: next prompt does not carry the preceding target tokens")
            prefix = body_prompt_cap
            suffix = n - (body_prompt_cap + len(windows) * target_cap)
            require(suffix >= 0, f"{book_id}: computed suffix is negative")
            full_windows += len(windows)

        target_sum = sum(w["target_count"] for w in windows)
        prompt_lengths = [w["prompt_count"] for w in windows]
        target_lengths = [w["target_count"] for w in windows]
        require(book_entry.get("scored_target_tokens") == target_sum, f"{book_id}: manifest scored-target total mismatch")
        require(book_entry.get("unscored_prefix_tokens") == prefix, f"{book_id}: manifest unscored prefix mismatch")
        require(book_entry.get("unscored_suffix_tokens") == suffix, f"{book_id}: manifest unscored suffix mismatch")
        require(book_entry.get("window_prompt_token_count_min") == min(prompt_lengths), f"{book_id}: manifest min prompt length mismatch")
        require(book_entry.get("window_prompt_token_count_max") == max(prompt_lengths), f"{book_id}: manifest max prompt length mismatch")
        require(book_entry.get("window_continuation_token_count_min") == min(target_lengths), f"{book_id}: manifest min target length mismatch")
        require(book_entry.get("window_continuation_token_count_max") == max(target_lengths), f"{book_id}: manifest max target length mismatch")
        unscored_prefix_total += prefix
        unscored_suffix_total += suffix

    expected_aggregates = {
        "book_count": cluster_count,
        "books_with_windows": cluster_count,
        "books_without_windows": 0,
        "independent_book_clusters": cluster_count,
        "window_count": window_total,
        "full_length_books": full_books,
        "full_length_window_count": full_windows,
        "short_book_fallback_count": fallback_books,
        "short_book_fallback_window_count": fallback_windows,
        "source_tokens_total": source_total,
        "scored_target_tokens_total": scored_total,
        "window_prompt_token_count_min": min(observed_prompt),
        "window_prompt_token_count_max": max(observed_prompt),
        "window_continuation_token_count_min": min(observed_target),
        "window_continuation_token_count_max": max(observed_target),
        "window_context_token_count_min": min(observed_context),
        "window_context_token_count_max": max(observed_context),
    }
    for key, expected in expected_aggregates.items():
        require(manifest.get(key) == expected, f"manifest.{key} mismatch: got {manifest.get(key)!r}, expected {expected!r}")
    require(manifest.get("window_lengths_variable") is (fallback_books > 0), "window_lengths_variable flag mismatch")
    require(manifest.get("window_stride_tokens") == target_cap, "window stride must equal the continuation cap")
    require(unscored_prefix_total + unscored_suffix_total + scored_total == source_total,
            "aggregate scored/unscored token accounting does not equal source token total")

    print("PG-19 prepared dataset validation passed")
    print(f"  source_books={cluster_count}; unique_cluster_id={cluster_count}")
    print(f"  windows={window_total} (full={full_windows}, short_fallback={fallback_windows})")
    print(f"  books: full_length={full_books}, short_fallback={fallback_books}, without_windows=0")
    print(f"  caps: context<={context_cap}, prompt<={prompt_cap}, target<={target_cap}")
    print(f"  actual prompt lengths: {min(observed_prompt)}..{max(observed_prompt)}")
    print(f"  actual target lengths: {min(observed_target)}..{max(observed_target)}")
    print(f"  actual context lengths: {min(observed_context)}..{max(observed_context)}")
    print(f"  source_tokens={source_total}; scored_target_tokens={scored_total}; "
          f"unscored_prefix={unscored_prefix_total}; unscored_suffix={unscored_suffix_total}")
    print(f"  prepared_jsonl_sha256={prepared_sha}")
    print(f"  tokenizer_model_sha256={manifest['tokenizer_model_sha256']}")
    if args.source_books:
        print(f"  source_books_sha256={manifest['source_books_sha256']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True, help="prepared token-window JSONL")
    parser.add_argument("--manifest", type=Path, required=True, help="schema-v2 preparer manifest")
    parser.add_argument("--source-books", type=Path, help="optional raw PG-19 books JSONL to hash-check")
    parser.add_argument("--model", type=Path, help="optional GGUF to hash-check against its pinned SHA")
    parser.add_argument("--expected-clusters", type=int, default=100)
    parser.add_argument("--context-cap", type=int, default=65536)
    parser.add_argument("--prompt-cap", type=int, default=49152)
    parser.add_argument("--target-cap", type=int, default=16384)
    parser.add_argument("--expected-model-sha256", default=EXPECTED_MODEL_SHA256)
    parser.add_argument("--allow-path-relocation", action="store_true",
                        help="allow verified files to live under a different absolute checkout path; all file hashes are still checked")
    return parser.parse_args()


if __name__ == "__main__":
    try:
        validate(parse_args())
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"PG-19 prepared dataset validation failed: {exc}", file=sys.stderr)
        sys.exit(1)
