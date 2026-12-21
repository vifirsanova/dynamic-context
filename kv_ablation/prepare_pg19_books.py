#!/usr/bin/env python3
"""Extract the pinned PG-19 test Parquet into deterministic one-book-per-line JSONL.

Requires pyarrow. The Parquet shard is a pinned mirror of the canonical PG-19 test split;
its exact SHA-256 is checked before any text is extracted.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

EXPECTED_TEST_SHA256 = "9aae5ddf035760257458cff08d2575d78a15f84eff867af7a87eff0681b01bfc"
EXPECTED_TEST_BOOKS = 100


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_book_id(url: str, row_index: int) -> str:
    match = re.search(r"/ebooks/(\d+)(?:/|$)", urlparse(url).path)
    if match:
        return "pg19-test-ebook-" + match.group(1)
    return f"pg19-test-row-{row_index:03d}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--expected-sha256", default=EXPECTED_TEST_SHA256)
    parser.add_argument("--expected-books", type=int, default=EXPECTED_TEST_BOOKS)
    args = parser.parse_args()

    if not args.parquet.is_file():
        parser.error(f"Parquet file does not exist: {args.parquet}")
    observed = sha256(args.parquet)
    if observed != args.expected_sha256:
        raise SystemExit(f"PG-19 Parquet SHA-256 mismatch: expected {args.expected_sha256}, got {observed}")

    try:
        import pyarrow.parquet as parquet
    except ImportError as error:
        raise SystemExit("Missing dependency pyarrow. Use a venv and install it with: python -m pip install pyarrow") from error

    table = parquet.read_table(
        args.parquet,
        columns=["short_book_title", "publication_date", "url", "text"],
    )
    books = table.to_pylist()
    if len(books) != args.expected_books:
        raise SystemExit(f"Expected {args.expected_books} PG-19 test books, found {len(books)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=args.out.name + ".", suffix=".tmp", dir=args.out.parent)
    count = 0
    seen = set()
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as target:
            for index, book in enumerate(books):
                title = book.get("short_book_title")
                url = book.get("url")
                text = book.get("text")
                year = book.get("publication_date")
                if not isinstance(title, str) or not isinstance(url, str) or not isinstance(text, str):
                    raise SystemExit(f"Malformed PG-19 row {index}: title/url/text must be strings")
                if not text:
                    raise SystemExit(f"Empty PG-19 book text at row {index}")
                book_id = make_book_id(url, index)
                if book_id in seen:
                    raise SystemExit(f"Duplicate PG-19 book id {book_id}")
                seen.add(book_id)
                record = {
                    "book_id": book_id,
                    "short_book_title": title,
                    "publication_date": year,
                    "url": url,
                    "text": text,
                    "source_dataset": "emozilla/pg19",
                    "source_split": "test",
                    "source_parquet_sha256": observed,
                }
                target.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                count += 1
        os.replace(temporary, args.out)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise

    print(f"source_sha256={observed}")
    print(f"books={count}")
    print(f"books_jsonl={args.out}")
    print(f"books_jsonl_sha256={sha256(args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
