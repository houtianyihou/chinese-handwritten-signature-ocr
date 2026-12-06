"""Decode official DGRL pages, resize lines to height 48, and split by writer."""
import argparse
import hashlib
import json
import re
import struct
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

PAGE = re.compile(r"^(\d+)-(.+)\.dgrl$", re.IGNORECASE)
VERSIONS = ["2.0", "2.1", "2.2"]
SPLITS = ["train", "val", "test"]


def page_writer(name):
    match = PAGE.fullmatch(Path(name).name)
    if match is None:
        raise ValueError(f"unexpected DGRL member: {name}")
    return f"{int(match.group(1)):03d}"


def rows_for_page(blob, member, version, split, out):
    """Read little-endian DGRL v2 pages; two-byte GBK codes use right NUL padding for ASCII."""
    header_size, = struct.unpack_from("<I", blob)
    if blob[4:7] != b"DGR" or not 36 <= header_size < len(blob):
        raise ValueError(f"invalid header: {member}")
    code_size, depth = struct.unpack_from("<HH", blob, header_size - 4)
    if code_size != 2 or depth != 8:
        raise ValueError(f"unsupported code/pixel size: {code_size}/{depth}")
    _, _, line_count = struct.unpack_from("<III", blob, header_size)
    pos = header_size + 12
    writer, page = page_writer(member), Path(member).stem
    folder = out / "images" / version / writer
    folder.mkdir(parents=True, exist_ok=True)
    for line in range(line_count):
        n, = struct.unpack_from("<I", blob, pos)
        pos += 4
        labels = []
        for i in range(n):
            code = blob[pos + 2*i:pos + 2*i+2].rstrip(b"\0")
            try:
                char = code.decode("gbk")
                if len(char) != 1 or not char.isprintable() and char != "\u3000":
                    char = "\ufffd"
            except UnicodeDecodeError:
                char = "\ufffd"
            labels.append(char)
        pos += n * code_size
        _, _, height, width = struct.unpack_from("<IIII", blob, pos)
        pos += 16
        end = pos + height * width
        if end > len(blob) or max(height, width, n) > 65535:
            raise ValueError(f"invalid bitmap in {member} line {line}")
        if n and width and height:
            image = Image.frombytes("L", (width, height), blob[pos:end])
            w = max(1, round(48 * width / height))
            image = image.resize((w, 48), Image.Resampling.LANCZOS)
            target = folder / f"{page}-{line:02d}.png"
            image.save(target, compress_level=1)
            yield {"image":target.as_posix(), "text":"".join(labels), "writer":writer,
                   "version":version, "width":w, "height":48, "page":page, "line":line,
                   "original_width":width, "original_height":height, "split":split}
        else:
            raise ValueError(f"zero size or empty label in {member} line {line}")
        pos = end
    if pos != len(blob):
        raise ValueError(f"unexpected trailing bytes in {member}: {len(blob) - pos}")


def extract_archive(job):
    archive_path, version, official, out, val_fraction, seed, wait_seconds = job
    deadline = time.monotonic() + wait_seconds
    while not archive_path.is_file() and time.monotonic() < deadline:
        time.sleep(3)
    with zipfile.ZipFile(archive_path) as archive:
        members = sorted(s for s in archive.namelist() if s.lower().endswith(".dgrl"))
        writers = sorted({page_writer(s) for s in members})
        heldout = set()
        if official == "Train":
            ranked = sorted(writers, key=lambda w: hashlib.sha256(f"{seed}:{version}:{w}".encode()).digest())
            heldout = set(ranked[:round(len(writers) * val_fraction)])
        result = []
        for member in members:
            writer = page_writer(member)
            split = "test" if official == "Test" else "val" if writer in heldout else "train"
            result.extend(rows_for_page(archive.read(member), member, version, split, out))
    shard = out / "by_archive" / f"{archive_path.stem}.jsonl"
    shard.parent.mkdir(exist_ok=True)
    tmp = shard.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fp:
        for row in result:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(shard)
    print(shard, len(result), flush=True)
    return result


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def summarize(rows):
    labels = Counter(c for row in rows for c in row["text"])
    return {"writers":len({row["writer"] for row in rows}),
            "pages":len({(row["version"], row["page"]) for row in rows}), "lines":len(rows),
            "characters":sum(labels.values()), "classes":len(labels),
            "unknown_code_characters":labels["\ufffd"],
            "unknown_code_lines":sum("\ufffd" in r["text"] for r in rows),
            "short_lines_2_to_4":sum(2 <= len(r["text"]) <= 4 for r in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--wait-seconds", type=int, default=0, help="Wait for incoming completed ZIPs")
    parser.add_argument("--versions", nargs="+", choices=VERSIONS, default=VERSIONS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(args.raw / f"HWDB{v}{s}.zip", v, s, args.out, args.val_fraction, args.seed, args.wait_seconds)
            for v in args.versions for s in ("Train", "Test")]
    by_split = defaultdict(list)
    with ProcessPoolExecutor(args.workers) as pool:
        for job, rows in zip(jobs, pool.map(extract_archive, jobs)):
            for row in rows:
                by_split[row["split"]].append(row)
            print(job[0].name, len(rows), flush=True)
    groups = [{r["writer"] for r in by_split[s]} for s in SPLITS]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
        raise ValueError("writer overlap across splits")
    stats = {"source_page":"https://nlpr.ia.ac.cn/databases/handwriting/Download.html",
             "format":"https://nlpr.ia.ac.cn/databases/handwriting/Offline_database.html",
             "writer_overlap":0, "height":48, "validation_fraction_of_official_train_writers":args.val_fraction,
             "split_seed":args.seed, "versions":{}, "splits":{}}
    train_chars = {ch for r in by_split["train"] for ch in r["text"]}
    for split in SPLITS:
        rows = by_split[split]
        dest = args.out / f"{split}.jsonl"
        tmp = dest.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as fp:
            for row in rows:
                fp.write(json.dumps(row,ensure_ascii=False) + "\n")
        tmp.replace(dest)
        stats["splits"][split] = summarize(rows)
        stats["splits"][split]["oov_wrt_train"] = sum(ch not in train_chars for r in rows for ch in r["text"])
    for v in args.versions:
        stats["versions"][v] = {s:summarize([r for r in by_split[s] if r["version"] == v]) for s in SPLITS}
    save_json(args.out / "stats.json", stats)
    print(json.dumps(stats["splits"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
