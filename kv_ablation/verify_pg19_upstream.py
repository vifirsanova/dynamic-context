#!/usr/bin/env python3
"""Verify the pinned Parquet mirror against the official PG-19 test objects.

The converter's raw JSONL is compared book-by-book with the public DeepMind
GCS test objects. The only accepted normalization is CRLF/CR to LF.
"""
import argparse
import base64
import concurrent.futures
import hashlib
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

EXPECTED_PARQUET_SHA256 = "9aae5ddf035760257458cff08d2575d78a15f84eff867af7a87eff0681b01bfc"
GCS_API = "https://storage.googleapis.com/storage/v1/b/deepmind-gutenberg/o"
GCS_OBJECTS = "https://storage.googleapis.com/deepmind-gutenberg/"


def get_json(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": "pg19-provenance-check/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def official_objects() -> dict[str, dict]:
    objects = {}
    page_token = None
    while True:
        params = {
            "prefix": "test/",
            "fields": "items(name,md5Hash,size),nextPageToken",
            "maxResults": "1000",
        }
        if page_token:
            params["pageToken"] = page_token
        payload = get_json(GCS_API + "?" + urllib.parse.urlencode(params))
        for item in payload.get("items", []):
            objects[item["name"]] = item
        page_token = payload.get("nextPageToken")
        if not page_token:
            return objects


def verify_one(book: dict, objects: dict[str, dict]) -> tuple[str, str]:
    url = book.get("url", "")
    match = re.search(r"/ebooks/(\d+)(?:/|$)", urllib.parse.urlparse(url).path)
    if not match:
        raise ValueError(f"Book URL has no Project Gutenberg ebook id: {url!r}")
    ebook_id = match.group(1)
    book_id = f"pg19-test-ebook-{ebook_id}"
    if book.get("book_id") != book_id:
        raise ValueError(f"book_id/URL mismatch for ebook {ebook_id}: {book.get('book_id')!r}")
    object_name = f"test/{ebook_id}.txt"
    metadata = objects.get(object_name)
    if metadata is None:
        raise ValueError(f"{object_name} is not in the official GCS test split")
    request = urllib.request.Request(GCS_OBJECTS + object_name, headers={"User-Agent": "pg19-provenance-check/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        raw = response.read()
    if len(raw) != int(metadata["size"]):
        raise ValueError(f"GCS size mismatch for {object_name}: {len(raw)} != {metadata['size']}")
    expected_md5 = base64.b64decode(metadata["md5Hash"])
    if hashlib.md5(raw).digest() != expected_md5:
        raise ValueError(f"GCS MD5 mismatch for {object_name}")
    official_text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    mirror_text = book.get("text")
    if not isinstance(mirror_text, str) or official_text != mirror_text:
        raise ValueError(f"Text mismatch after newline normalization for {object_name}")
    return ebook_id, hashlib.sha256(official_text.encode("utf-8")).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--books", type=Path, required=True, help="One-book-per-line JSONL from prepare_pg19_books.py")
    parser.add_argument("--out", type=Path, required=True, help="Write provenance report JSON")
    parser.add_argument("--expected-parquet-sha256", default=EXPECTED_PARQUET_SHA256)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 32:
        parser.error("--workers must be between 1 and 32")
    if not args.books.is_file():
        parser.error(f"Raw books JSONL not found: {args.books}")

    books = [json.loads(line) for line in args.books.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [book.get("book_id") for book in books]
    if len(books) != 100 or len(set(ids)) != 100:
        raise SystemExit(f"Expected 100 unique books; got rows={len(books)}, unique_ids={len(set(ids))}")
    source_hashes = {book.get("source_parquet_sha256") for book in books}
    if source_hashes != {args.expected_parquet_sha256}:
        raise SystemExit(f"Raw JSONL is not tied to the expected Parquet SHA-256: {source_hashes}")

    objects = official_objects()
    if len(objects) != 100:
        raise SystemExit(f"Official GCS test prefix should have 100 objects, got {len(objects)}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        verified = list(pool.map(lambda book: verify_one(book, objects), books))
    expected_ids = {name.removeprefix("test/").removesuffix(".txt") for name in objects}
    if {ebook_id for ebook_id, _ in verified} != expected_ids:
        raise SystemExit("Parquet mirror ebook IDs do not equal the official GCS test-split IDs")

    report = {
        "status": "verified",
        "canonical_source": "gs://deepmind-gutenberg/test/",
        "official_test_object_count": len(objects),
        "mirror_book_count": len(books),
        "matching_unique_ebook_ids": len(verified),
        "matching_texts_after_newline_normalization": len(verified),
        "text_normalization": "CRLF and CR converted to LF; no other transformation",
        "source_parquet_sha256": args.expected_parquet_sha256,
        "raw_books_jsonl_sha256": hashlib.sha256(args.books.read_bytes()).hexdigest(),
        "verified_ebook_ids": sorted(ebook_id for ebook_id, _ in verified),
        "normalized_text_sha256_by_ebook_id": dict(sorted(verified)),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(verified)}/100 PG-19 test books against official GCS objects.")
    print(f"Report: {args.out}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        raise SystemExit(f"PG-19 upstream verification failed: {error}") from error
