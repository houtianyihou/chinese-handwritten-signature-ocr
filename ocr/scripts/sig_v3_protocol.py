"""Protect prior artifacts and freeze the V3 comparison before reading test references."""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "artifacts/sig_v3"
PROTOCOL = V3 / "protocol"
BASELINES = ("artifacts/model.pt", "artifacts/hwdb12_mix", "artifacts/sig_v2")
TASKS = ("lines", "short", "single", "full_gnt", "names", "msds")
METHODS = ("greedy", "beam", "best_of_8", "best_of_16")
COUNTS = dict(zip(TASKS, (10449, 2700, 2700, 776523, 41, 17)))
MANIFESTS = {"lines": "data/processed/val.jsonl", "short": "data/hwdb1/processed/val.jsonl",
             "single": "data/hwdb1/processed/val_single.jsonl", "names": "data/sig_v3/val_names.jsonl"}
PLAN = {"tasks": COUNTS, "algorithms": METHODS, "weight_selection": "best four-domain EMA of the seven hybrid epochs",
        "decoder_selection": "minimum unweighted mean of validation line CER, short CER, single error and open-name error",
        "tie_break_order": METHODS, "modes": {task: ("signature" if task in {"names","msds"} else "general") for task in TASKS},
        "bootstrap": {"draws": 2000, "seed": 2026, "unit": "writer; reference-name proxy for MSDS"},
        "latency": {"batch_size": 1, "samples_per_domain": 50, "sample_method": "smallest SHA256 of source ID",
                    "warmup": "one untimed full pass of each timing cohort", "timed_passes": 3,
                    "boundary": "in-memory PIL image -> preprocessing, algorithm and returned result, synchronized GPU"},
        "historical_comparison": "reuse the five locked V2 predictions on identical source records"}
def read(path):
    return json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()
def store(path,obj):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    os.replace(temp,path)
def freeze(path,data):
    if path.exists():
        if read(path)!=json.loads(json.dumps(data)):
            raise ValueError(f"An incompatible record already exists at {path}")
    else:
        store(path,data)
def fingerprints():
    groups={}
    for rel in BASELINES:
        root=ROOT/rel
        if not root.exists():
            raise FileNotFoundError(root)
        files=sorted(x for x in root.rglob("*") if x.is_file()) if root.is_dir() else [root]
        digest=hashlib.sha256()
        for file in files:
            info=file.stat()
            digest.update(f"{file.relative_to(ROOT)}\0{info.st_size}\0{info.st_mtime_ns}\0{sha(file)}\n".encode())
        groups[rel]={"files":len(files),"sha256_of_paths_sizes_mtimes_contents":digest.hexdigest()}
    return groups
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["before","after"])
    args=parser.parse_args()
    freeze(PROTOCOL/"plan.json",PLAN)
    result=fingerprints()
    if args.phase=="after" and result!=read(PROTOCOL/"before.json"):
        raise ValueError("Protected prior artifacts changed")
    freeze(PROTOCOL/(args.phase+".json"),result)
    print(args.phase,result,flush=True)
if __name__=="__main__":
    main()
