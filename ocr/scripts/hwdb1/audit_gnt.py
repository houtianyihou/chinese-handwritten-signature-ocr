"""Audit HWDB1 manifests against the individual byte offsets of the full GNT index."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from prepare_gnt import MANIFESTS, SPLITS, load_dgrl_writers


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path("data/hwdb1/processed"))
    ap.add_argument("--hwdb2",type=Path,default=Path("data/processed"))
    ap.add_argument("--vocab",type=Path,default=Path("data/pretrained/ppocrv5/preprocessor_config.json"))
    args = ap.parse_args()
    if not (args.root / "READY").exists():
        raise ValueError("preparation has not completed")
    vocab = set(json.loads(args.vocab.read_text())["character_list"])
    dgrl = load_dgrl_writers(args.hwdb2)
    source = {}
    with (args.root / "index.jsonl").open() as fp:
        for line in fp:
            info = json.loads(line)
            writer = info["writer"]
            if writer in source:
                raise ValueError(f"duplicate index for writer {writer}")
            source[writer] = info
    missing = set(dgrl) - set(source)
    if missing:
        raise ValueError(f"missing HWDB2 authors: {sorted(missing)}")
    for writer,(version,split) in dgrl.items():
        record=source[writer]
        if record["split"] != split or record["version"][2:] != version[2:]:
            raise ValueError(f"GNT vs DGRL writer mismatch: {writer}")
    used = {writer:np.zeros(r["all_records"],dtype=bool) for writer,r in source.items()}
    total_offsets = Counter()
    report = {}
    distributions = defaultdict(Counter)
    for subset in MANIFESTS:
        path=args.root/(subset+".jsonl")
        roles = Counter()
        digest=hashlib.sha256()
        old_writer = None
        images = rows = 0
        seen_paths = set()
        with path.open("rb") as fp:
            for raw in fp:
                digest.update(raw)
                row=json.loads(raw)
                writer=row["writer"]
                info=source[writer]
                if writer != old_writer:
                    index=np.load(info["index"])
                    old_writer=writer
                if not subset.startswith(info["split"]) or row["split"]!=info["split"]:
                    raise ValueError("manifest writer assigned to wrong fold")
                if row["source_archive"]!=info["source_archive"] or row["source_member"]!=info["source_member"]:
                    raise ValueError("manifest source does not match writer index")
                offsets=np.array(row["offsets"],dtype=np.uint32)
                ids=np.searchsorted(index["offset"],offsets)
                if len(set(offsets.tolist()))!=len(ids) or (ids>=len(index)).any() or (index["offset"][ids]!=offsets).any():
                    raise ValueError(f"invalid/duplicate byte offsets in row: {row['image']}")
                truth="".join(chr(n) for n in index["codepoint"][ids])
                if truth!=row["text"]:
                    raise ValueError(f"manifest label differs from GNT index: {row['image']}")
                if used[writer][ids].any():
                    raise ValueError(f"glyph duplicated across synthetic rows: {row['image']}")
                used[writer][ids]=True
                if row["image"] in seen_paths:
                    raise ValueError(f"duplicate rendered image: {row['image']}")
                seen_paths.add(row["image"])
                with Image.open(row["image"]) as im:
                    if im.mode!="L" or im.size!=(row["width"],48) or row["height"]!=48:
                        raise ValueError(f"unexpected rendered image shape: {row['image']}")
                    im.verify()
                images+=1
                rows+=1
                roles[len(ids)]+=1
                total_offsets[subset]+=len(ids)
                distributions[subset].update(truth)
        report[subset]={"rows":rows,"png_crc_and_dimensions_verified":images,"glyphs":total_offsets[subset],
                        "lengths":dict(sorted(roles.items())),"class_count":len(distributions[subset]),
                        "outside_model_vocabulary":sum(n for c,n in distributions[subset].items() if c not in vocab),
                        "manifest_sha256":digest.hexdigest()}
    train_raw=train_eligible=train_used=0
    by_version=defaultdict(Counter)
    for writer,info in source.items():
        if info["split"]!="train":
            continue
        records=np.load(info["index"])
        allowed=np.fromiter((0x4e00<=c<=0x9fff and chr(c) in vocab for c in records["codepoint"]),
                            dtype=bool,count=len(records))
        allowed &= (records["width"]>0) & (records["height"]>0)
        if not np.array_equal(allowed,used[writer]):
            raise ValueError(f"training glyphs omitted or noneligible glyphs included: writer {writer}")
        train_raw+=len(records)
        train_eligible+=int(allowed.sum())
        train_used+=int(used[writer].sum())
        by_version[info["version"]].update(raw=len(records),eligible=int(allowed.sum()),used=int(used[writer].sum()))
    result={"manifests":report,"cross_fold_and_cross_dataset_writer_overlap":0,
            "duplicate_glyph_records_in_manifests":0,"full_source_index_count":sum(r["all_records"] for r in source.values()),
            "matched_hwdb2_writer_assignments":len(dgrl),"train_raw_records":train_raw,"train_eligible_records":train_eligible,
            "train_used_distinct_records":train_used,"train_distinct_records_by_version":dict(by_version),
            "train_union_classes":len(distributions["train"].keys() | distributions["train_full"].keys()),
            "split_writers":{s:sum(r["split"]==s for r in source.values()) for s in SPLITS}}
    dest=args.root/"audit.json"
    dest.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
