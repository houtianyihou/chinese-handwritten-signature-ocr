"""Index CASIA GNT glyphs and assemble same-writer sequences with disjoint glyph records."""
import argparse
import hashlib
import io
import json
import os
import random
import re
import shutil
import struct
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from download_gnt import NAMES

RECORD = struct.Struct("<I2sHH")
INDEX_DTYPE = np.dtype([("offset","<u4"), ("codepoint","<u4"), ("width","<u2"), ("height","<u2")])
SPLITS = ("train", "val", "test")
MANIFESTS = ("train", "train_full", "val", "val_single", "test", "test_single")
VERSIONS = ("1.0", "1.1", "1.2")
AUTHOR = re.compile(r"^(\d+)-[ft]\.gnt$", re.IGNORECASE)
VOCAB = set()
INK_LUT = [255 if i < 245 else 0 for i in range(256)]


@lru_cache(maxsize=65536)
def decode_tag(tag):
    try:
        char = tag.rstrip(b"\0").decode("gbk")
    except UnicodeDecodeError:
        return "\ufffd"
    return char if len(char) == 1 else "\ufffd"


def iter_glyphs(blob, *, include_empty=False):
    """Yield (offset, label, width, height, pixels). Zero-area official records have no image.
    
    Pass include_empty=True for an exhaustive raw index, including zero-area placeholders.
    """
    view = memoryview(blob)
    pos = 0
    while pos < len(view):
        if len(view) - pos < RECORD.size:
            raise ValueError(f"truncated GNT header at byte {pos}")
        size, tag, width, height = RECORD.unpack_from(view, pos)
        if size != 10 + width * height or pos + size > len(view):
            raise ValueError(f"invalid GNT bitmap at byte {pos}")
        if width and height or include_empty:
            yield pos, decode_tag(tag), width, height, view[pos+10:pos+size]
        pos += size


def writer_id(member):
    match = AUTHOR.fullmatch(Path(member).name)
    if not match:
        raise ValueError(f"unrecognized GNT member {member!r}")
    return f"{int(match.group(1)):03d}"


def read_roster(raw, wait_seconds):
    """Use the local ZIP directory. While downloading, its tiny official HTTP tail suffices."""
    roster = {}
    for name in NAMES:
        src = raw / name
        if src.is_file():
            file = src
        elif wait_seconds:
            url = "https://nlpr.ia.ac.cn/databases/Download/Offline/CharData/" + name
            req = urllib.request.Request(url, headers={"Range":"bytes=-65536"})
            with urllib.request.urlopen(req, timeout=35) as response:
                if response.status != 206:
                    raise ValueError("official archive does not support range reads")
                file = io.BytesIO(response.read())
        else:
            raise FileNotFoundError(src)
        with zipfile.ZipFile(file) as archive:
            members = sorted(n for n in archive.namelist() if n.lower().endswith(".gnt"))
        for member in members:
            writer = writer_id(member)
            if writer in roster:
                raise ValueError(f"repeated writer {writer} in GNT archives")
            roster[writer] = {"source_archive":name,"source_member":member,"version":name[3:6]}
    return roster


def load_dgrl_writers(root):
    writers = {}
    for split in SPLITS:
        with (root / (split + ".jsonl")).open(encoding="utf-8") as fp:
            for line in fp:
                row = json.loads(line)
                writer = f"{int(row['writer']):03d}"
                value = (row["version"], split)
                if writers.setdefault(writer, value) != value:
                    raise ValueError(f"inconsistent HWDB2 split: {writer}")
    return writers


def digest(*parts):
    return hashlib.sha256(":".join(map(str,parts)).encode()).digest()


def plan_writers(args, roster, dgrl):
    unknown = set(dgrl) - set(roster)
    if unknown:
        raise ValueError(f"HWDB2 writers absent from GNT roster: {sorted(unknown)}")
    grouped = defaultdict(list)
    for writer, info in roster.items():
        official_test = "Test" in info["source_archive"]
        if writer in dgrl:
            v2, split = dgrl[writer]
            if v2[2:] != info["version"][2:] or official_test != (split == "test"):
                raise ValueError(f"GNT/HWDB2 version or official split mismatch: {writer}")
        elif official_test:
            split = "test"
        else:
            raise ValueError(f"GNT training writer has no known HWDB2 fold: {writer}")
        info["split"] = split
        info["writer"] = writer
        grouped[info["version"], split].append(writer)
    for (version,split), members in grouped.items():
        members.sort(key=lambda w:digest(args.seed,version,split,w))
        total = args.train_short_per_version if split=="train" else args.eval_per_version
        q,r = divmod(total,len(members))
        start = 0
        for rank,writer in enumerate(members):
            n = q + int(rank < r)
            roster[writer].update({"start":start,"short_rows":n,"rank":rank,"writers_in_fold":len(members)})
            start += n
        assert start == total
    return grouped


def initialize_worker(vocab):
    global VOCAB
    VOCAB = set(vocab)


def render_line(blob, chosen, rng):
    """Join real foreground glyphs on a common baseline; keep narrow/wide glyph aspect ratios."""
    glyphs = []
    for offset, _, width, height in chosen:
        source = Image.frombytes("L", (width,height), blob[offset+10:offset+10+width*height])
        bounds = source.point(INK_LUT).getbbox()
        if bounds:
            source = source.crop(bounds)
        target_h = rng.randint(35,42)
        scale = min(target_h / source.height, 60 / source.width)
        glyph = source.resize((max(1, round(source.width*scale)), max(1, round(source.height*scale))),
                              Image.Resampling.LANCZOS)
        glyphs.append((glyph, rng.randint(2,5), rng.randint(42,45) - glyph.height))
    line = Image.new("L", (4 + sum(image.width+gap for image,gap,_ in glyphs),48), 255)
    x = 2
    for glyph,gap,y in glyphs:
        line.paste(glyph,(x,y))
        x += glyph.width+gap
    return line


def spaced_selection(records, n, rank, num_writers):
    # Sort by character then sample at uniform ranks. Rotating the phase across
    # writers spreads coverage while retaining rare classes' original frequency.
    ordered = sorted(records,key=lambda rec:(rec[1],rec[0]))
    if n > len(ordered):
        raise ValueError(f"requested {n} samples from {len(ordered)} candidates")
    phase = (rank + 0.5) / num_writers
    selected = {int((j+phase)*len(ordered)/n) for j in range(n)} if n else set()
    if len(selected) != n:
        raise ValueError("nonunique stratified selection")
    return [rec for i,rec in enumerate(ordered) if i in selected], [rec for i,rec in enumerate(ordered) if i not in selected]


def pack_sizes(n, rng):
    if not n:
        return []
    groups = max(1, round(n/9))
    sizes = []
    for remaining in range(groups-1, -1, -1):
        low = max(8, n-10*remaining)
        high = min(10, n-8*remaining)
        size = rng.randint(low,high) if low<=high else n
        sizes.append(size)
        n -= size
    if n or any(s<8 or s>10 for s in sizes):
        raise ValueError(f"cannot cover remaining training glyphs with valid lengths: {sizes}")
    return sizes


def atomic_json(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    tmp.replace(path)


def process_writer(job):
    raw,out,info,seed,script_hash,vocab_hash = job
    archive,member,writer,split,version = (info[k] for k in ("source_archive","source_member","writer","split","version"))
    base = out/"by_writer"/version/writer
    base.mkdir(parents=True,exist_ok=True)
    receipt = base/"receipt.json"
    with zipfile.ZipFile(raw/archive) as z:
        crc = z.getinfo(member).CRC
        key = hashlib.sha256(repr((info,seed,script_hash,vocab_hash,crc)).encode()).hexdigest()
        if receipt.exists():
            previous=json.loads(receipt.read_text())
            if previous.get("key")==key:
                return previous
        blob = z.read(member)
    rows=[(offset,char,width,height) for offset,char,width,height,_ in iter_glyphs(blob, include_empty=True)]
    index = np.array([(o,ord(c),w,h) for o,c,w,h in rows],dtype=INDEX_DTYPE)
    index_path=base/"records.npy"
    np.save(index_path,index)
    valid = [row for row in rows if row[2] and row[3]]
    cjk = [row for row in valid if "\u4e00" <= row[1] <= "\u9fff"]
    missing = Counter(row[1] for row in cjk if row[1] not in VOCAB)
    eligible = [rec for rec in cjk if rec[1] in VOCAB] if split=="train" else cjk
    count = info["short_rows"]
    sizes=[2+(i%3) for i in range(info["start"],info["start"]+count)]
    selected,rest=spaced_selection(eligible,sum(sizes)+(0 if split=="train" else count),
                                   info["rank"],info["writers_in_fold"])
    rng=random.Random(int.from_bytes(digest(seed,version,writer,split)[:8],"big"))
    rng.shuffle(selected)
    rng.shuffle(rest)
    short_end=sum(sizes)
    subsets=[(split, selected[:short_end], sizes)]
    if split=="train":
        subsets.append(("train_full", rest, pack_sizes(len(rest),rng)))
    else:
        subsets.append((split+"_single",selected[short_end:],[1]*count))
    written_offsets=set()
    details={}
    for subset, records, lengths in subsets:
        images=out/"images"/subset/version/writer
        images.mkdir(parents=True,exist_ok=True)
        shard=base/(subset+".jsonl")
        tmp=shard.with_suffix(".part")
        pointer=0
        histogram=Counter()
        classes=Counter()
        with tmp.open("w",encoding="utf-8") as fp:
            for row_number,length in enumerate(lengths):
                chosen=records[pointer:pointer+length]
                offsets=[r[0] for r in chosen]
                if len(chosen)!=length or written_offsets.intersection(offsets):
                    raise ValueError(f"source glyph reuse in {member}")
                written_offsets.update(offsets)
                text="".join(r[1] for r in chosen)
                classes.update(text)
                histogram[length]+=1
                image=render_line(blob,chosen,rng)
                path=images/f"{row_number:04d}.png"
                image.save(path,compress_level=1)
                hand={"image":path.as_posix(),"text":text,"writer":writer,"version":version,
                      "width":image.width,"height":image.height,"split":split,
                      "source_archive":archive,"source_member":member,"offsets":offsets}
                fp.write(json.dumps(hand,ensure_ascii=False,separators=(",",":"))+"\n")
                pointer+=length
        if pointer!=len(records):
            raise ValueError(f"incomplete grouping: {member}")
        tmp.replace(shard)
        details[subset]={"rows":len(lengths),"glyphs":pointer,"lengths":dict(histogram),
                         "classes":"".join(sorted(classes))}
    if split=="train" and written_offsets!={r[0] for r in eligible}:
        raise ValueError(f"training data coverage failure for {member}")
    result={**info,"key":key,"source_member_crc32":f"{crc:08x}","index":index_path.as_posix(),
            "all_records":len(rows),"available_images":len(valid),"zero_area_records":len(rows)-len(valid),
            "empty_record_labels":dict(Counter(r[1] for r in rows if not r[2] or not r[3])),"han_records":len(cjk),"invalid_label_records":sum(r[1]=="\ufffd" for r in rows),
            "eligible_records":len(eligible),"unsupported_han":dict(missing),"unique_used_offsets":len(written_offsets),
            "details":details}
    atomic_json(receipt,result)
    return result


def publish(out, results, roster, dgrl, args):
    aggregate={}
    for subset in MANIFESTS:
        dst=out/(subset+".jsonl")
        temp=dst.with_suffix(".part")
        ns=chars=0
        versions=defaultdict(Counter)
        classes=set()
        lengths=Counter()
        authors=set()
        with temp.open("wb") as fp:
            for r in results:
                d=r["details"].get(subset)
                if not d:
                    continue
                shard=Path(r["index"]).parent/(subset+".jsonl")
                with shard.open("rb") as source:
                    shutil.copyfileobj(source,fp)
                authors.add(r["writer"])
                ns+=d["rows"]
                chars+=d["glyphs"]
                classes.update(d["classes"])
                lengths.update({int(k):v for k,v in d["lengths"].items()})
                versions[r["version"]].update(rows=d["rows"],glyphs=d["glyphs"],writers=1)
        temp.replace(dst)
        aggregate[subset]={"rows":ns,"glyphs":chars,"classes":len(classes),"writers":len(authors),
                           "length_hist":dict(sorted(lengths.items())),"versions":dict(versions)}
    split_stats={}
    for split in SPLITS:
        selected=[r for r in results if r["split"]==split]
        unsupported=Counter()
        for r in selected:
            unsupported.update(r["unsupported_han"])
        split_stats[split]={k:sum(r[k] for r in selected) for k in
            ("all_records","available_images","zero_area_records","han_records","eligible_records","unique_used_offsets","invalid_label_records")}
        split_stats[split].update({"writers":len(selected),"unsupported_han":dict(unsupported)})
    if split_stats["train"]["eligible_records"] != aggregate["train"]["glyphs"]+aggregate["train_full"]["glyphs"]:
        raise ValueError("global training coverage mismatch")
    summary={"seed":args.seed,"source":"https://nlpr.ia.ac.cn/databases/handwriting/Download.html",
             "format":"https://nlpr.ia.ac.cn/databases/handwriting/Offline_database.html",
             "roster_count":len(roster),"matched_hwdb2_writers":len(dgrl),
             "hwdb1_only_writers":{w:r["split"] for w,r in roster.items() if w not in dgrl},
             "cross_version_train_vs_val_test_writer_overlap":0,
             "split_stats":split_stats,"manifests":aggregate}
    atomic_json(out/"stats.json",summary)
    atomic_json(out/"writers.json",{w:{k:v for k,v in r.items() if k in ("source_archive","source_member","version","split")} for w,r in roster.items()})
    with (out/"index.jsonl").open("w",encoding="utf-8") as fp:
        for r in results:
            fp.write(json.dumps({k:v for k,v in r.items() if k not in ("details","key")},ensure_ascii=False)+"\n")
    (out/"READY").write_text("complete\n")
    print(json.dumps(aggregate,ensure_ascii=False),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw",type=Path,default=Path("data/hwdb1/raw"))
    ap.add_argument("--out",type=Path,default=Path("data/hwdb1/processed"))
    ap.add_argument("--hwdb2",type=Path,default=Path("data/processed"))
    ap.add_argument("--vocab",type=Path,default=Path("data/pretrained/ppocrv5/preprocessor_config.json"))
    ap.add_argument("--workers",type=int,default=8)
    ap.add_argument("--seed",type=int,default=2026)
    ap.add_argument("--train-short-per-version",type=int,default=15000)
    ap.add_argument("--eval-per-version",type=int,default=900)
    ap.add_argument("--wait-seconds",type=int,default=0)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    roster=read_roster(args.raw,args.wait_seconds)
    dgrl=load_dgrl_writers(args.hwdb2)
    groups=plan_writers(args,roster,dgrl)
    print("GNT writer plans:",{str(k):len(v) for k,v in sorted(groups.items())},flush=True)
    vocab=json.loads(args.vocab.read_text())["character_list"]
    vocab_hash=hashlib.sha256(args.vocab.read_bytes()).hexdigest()
    script_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    results=[]
    submitted=set()
    completed=Counter()
    deadline=time.monotonic()+args.wait_seconds
    with ProcessPoolExecutor(args.workers,initializer=initialize_worker,initargs=(vocab,)) as pool:
        pending={}
        while len(results)<len(roster):
            for writer,i in roster.items():
                if writer in submitted or not (args.raw/i["source_archive"]).is_file():
                    continue
                job=(args.raw,args.out,i,args.seed,script_hash,vocab_hash)
                pending[pool.submit(process_writer,job)]=writer
                submitted.add(writer)
            ready=[f for f in pending if f.done()]
            for f in ready:
                row=f.result()
                pending.pop(f)
                results.append(row)
                completed[row["source_archive"]]+=1
                if len(results)%50==0 or len(results)==len(roster):
                    print(f"processed {len(results)}/{len(roster)} writers",dict(completed),flush=True)
            if len(submitted)<len(roster) and time.monotonic()>=deadline:
                raise TimeoutError("missing GNT archives")
            if len(results)<len(roster):
                time.sleep(1)
    publish(args.out,sorted(results,key=lambda r:(r["version"],r["writer"])),roster,dgrl,args)


if __name__=="__main__":
    main()
