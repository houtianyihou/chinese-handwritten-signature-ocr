"""Fetch all ten original CASIA HWDB1 GNT ZIPs from the official download index."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import time
import urllib.request
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin

INDEX = "https://nlpr.ia.ac.cn/databases/handwriting/Download.html"
NAMES = [
    f"Gnt1.{version}TrainPart{part}.zip"
    for part in range(1, 4) for version, parts in ((0, 3), (1, 2), (2, 2)) if part <= parts
] + [f"Gnt1.{version}Test.zip" for version in range(3)]
CHUNK = 16 * 1024 * 1024


class Links(HTMLParser):
    def handle_starttag(self, tag, attrs):
        if tag.lower() == "a":
            href = dict(attrs).get("href", "")
            name = href.rsplit("/", 1)[-1]
            if name in NAMES:
                self.urls[name] = urljoin(INDEX, href)


def fetch_range(job):
    url, start, stop, path = job
    if path.is_file() and path.stat().st_size == stop - start:
        return
    tmp = path.with_suffix(".tmp")
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{stop - 1}"})
            with urllib.request.urlopen(req, timeout=65) as response, tmp.open("wb") as target:
                expected = f"bytes {start}-{stop - 1}/"
                if response.status != 206 or not response.headers.get("Content-Range", "").startswith(expected):
                    raise ValueError("unexpected Content-Range for " + url)
                shutil.copyfileobj(response, target, 256 * 1024)
            if tmp.stat().st_size != stop - start:
                raise IOError(f"incomplete range {start}-{stop}")
            tmp.replace(path)
            return
        except (ValueError, OSError):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def verify(path):
    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"{path}: CRC failed: {bad}")
        pages = sum(i.filename.lower().endswith(".gnt") for i in archive.infolist())
        if not pages:
            raise ValueError(f"{path}: no GNT members")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"bytes": path.stat().st_size, "sha256": digest.hexdigest(), "gnt_members": pages, "zip_crc": "passed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/hwdb1/raw"))
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    args.raw.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(INDEX, timeout=30) as response:
        index = response.read()
    (args.raw / "Download.html").write_bytes(index)
    links = Links()
    links.urls = {}
    links.feed(index.decode("utf-16" if index[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8"))
    if set(links.urls) != set(NAMES):
        raise ValueError("missing links in official index")
    manifest = {"index": INDEX, "files": {}}
    # Each archive is independently verified, so a rerun can reuse completed files.
    for name in NAMES:
        path, url = args.raw / name, links.urls[name]
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as response:
            size = int(response.headers["Content-Length"])
        if not path.exists():
            work = args.raw / (name + ".chunks")
            work.mkdir(exist_ok=True)
            prefix = args.raw / (name + ".part")
            prefix_size = prefix.stat().st_size if prefix.exists() else 0
            if prefix_size > size:
                raise ValueError(f"oversized prefix {prefix}")
            jobs = [(url, start, min(start + CHUNK, size), work / f"{start:012d}.bin")
                    for start in range(prefix_size, size, CHUNK)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                list(pool.map(fetch_range, jobs))
            assembled = work / "assembled.zip"
            with assembled.open("wb") as target:
                for source in ([prefix] if prefix_size else []) + [job[3] for job in jobs]:
                    with source.open("rb") as reader:
                        shutil.copyfileobj(reader, target, 1024 * 1024)
            if assembled.stat().st_size != size:
                raise ValueError(f"archive size mismatch: {name}")
            details = verify(assembled)
            assembled.replace(path)
            for _, _, _, part in jobs:
                part.unlink()
            if prefix_size:
                prefix.unlink()
            work.rmdir()
        else:
            if path.stat().st_size != size:
                raise ValueError(f"archive size mismatch: {name}")
            details = verify(path)
        manifest["files"][name] = {"url": url, **details}
        target = args.raw / "sources.json"
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(tmp, target)
        print(name, details, flush=True)


if __name__ == "__main__":
    main()
