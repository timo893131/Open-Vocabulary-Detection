"""
Download SHEL5K (5,000 PNG + 5,000 Pascal VOC XML) from Mendeley Data.

Mendeley serves this dataset as 10,000 individual files rather than one archive, so
this lists them through Mendeley's public file API (paged with ``$start`` / ``$limit``,
as documented in docs/superpowers/plans/ppe-round1-task1-dataset-report.md) and
downloads each one, verifying its size. Re-running skips files already complete.

    python scripts/download_shel5k.py --out /content/data/shel5k

Layout written: ``<out>/images/*.png`` and ``<out>/annotations/*.xml``.

If the API changes, download the dataset by hand from
https://data.mendeley.com/datasets/9rcv8mm682/4 and arrange it in the same layout.
"""
import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATASET = "9rcv8mm682"
VERSION = 4
LIST_URL = "https://data.mendeley.com/api/datasets/{ds}/files?version={v}&$limit={limit}&$start={start}"
EXPECTED = 10000


def http_get(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "dataset-downloader"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def list_files(fetch=http_get, page=1000):
    files, start = [], 0
    while True:
        batch = json.loads(fetch(LIST_URL.format(ds=DATASET, v=VERSION, limit=page, start=start)))
        if isinstance(batch, dict):  # tolerate a wrapped response
            batch = batch.get("results") or batch.get("files") or []
        if not batch:
            break
        files.extend(batch)
        if len(batch) < page:
            break
        start += page
    return files


def entry_info(entry):
    """(file name, size or None, download url) from one API entry."""
    name = entry.get("filename") or entry.get("name")
    details = entry.get("content_details") or {}
    size = entry.get("size") or details.get("size")
    url = details.get("download_url") or entry.get("download_url")
    return name, (int(size) if size is not None else None), url


def target_path(out, name):
    sub = "images" if name.lower().endswith(".png") else "annotations" if name.lower().endswith(".xml") else None
    return None if sub is None else Path(out) / sub / name


def download_one(entry, out, fetch=http_get, retries=5):
    name, size, url = entry_info(entry)
    path = target_path(out, name)
    if path is None or url is None:
        return "skipped"
    if path.exists() and (size is None or path.stat().st_size == size):
        return "exists"
    for attempt in range(retries):
        try:
            data = fetch(url, timeout=120)
            if size is not None and len(data) != size:
                raise IOError(f"{name}: got {len(data)} bytes, expected {size}")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(path)
            return "downloaded"
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/shel5k")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    files = list_files()
    print(f"listed {len(files)} files (expected {EXPECTED})")
    with ThreadPoolExecutor(args.workers) as ex:
        results = list(ex.map(lambda e: download_one(e, args.out), files))
    counts = {k: results.count(k) for k in set(results)}
    n_png = len(list((Path(args.out) / "images").glob("*.png")))
    n_xml = len(list((Path(args.out) / "annotations").glob("*.xml")))
    print(counts, f"images={n_png} annotations={n_xml}")
    if n_png != 5000 or n_xml != 5000:
        raise SystemExit("incomplete download: re-run, or download by hand (see docstring)")


if __name__ == "__main__":
    main()
