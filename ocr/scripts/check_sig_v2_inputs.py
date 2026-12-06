"""Fingerprint protected inputs without using transcriptions for experiment selection."""
import argparse
import hashlib
import json
import os
from pathlib import Path

GROUPS = ("artifacts/model.pt", "artifacts/hwdb12_mix", "data/processed",
          "data/hwdb1/processed", "data/name_probe", "configs/msds_public_figures",
          "data/raw", "data/hwdb1/raw", "data/msds_public_figure")
OUT = Path("artifacts/sig_v2/protocol")


def fingerprint(root):
    digest = hashlib.sha256()
    total = n = 0
    def add(path):
        nonlocal total, n
        stat = path.stat()
        # Change time catches content changes even if mtime was restored.
        digest.update(f"{path}\0{stat.st_size}\0{stat.st_mtime_ns}\0{stat.st_ctime_ns}\n".encode())
        if path.suffix in {".json",".jsonl",".pt",".zip"}:
            with path.open("rb") as source:
                digest.update(hashlib.file_digest(source,"sha256").digest())
        total += stat.st_size
        n += 1
    if root.is_file():
        add(root)
    else:
        if not root.is_dir():
            raise FileNotFoundError(root)
        for directory, dirs, files in os.walk(root):
            dirs.sort()
            for name in sorted(files):
                add(Path(directory,name))
    return {"file_count":n,"total_bytes":total,"fingerprint":digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["before","after"])
    phase = parser.parse_args().phase
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/(phase+".json")
    value = {g:fingerprint(Path(g)) for g in GROUPS}
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError(f"Protected inputs differ from existing {path}")
    if phase=="after" and json.loads((OUT/"before.json").read_text()) != value:
        raise ValueError("Protected inputs have changed")
    if not path.exists():
        path.write_text(json.dumps(value,indent=2)+"\n")
    print(phase,path,[(g,v["file_count"]) for g,v in value.items()])

if __name__=="__main__":
    main()
