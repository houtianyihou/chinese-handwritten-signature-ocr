"""Measure the locked recognizers' single-image CUDA memory on the same validation names."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
from PIL import Image

from eval_ablation import LOCK, OUT, STAGES, executable, rows_for, run_prepared, sha, store, verify_lock
from infer import prepare_image
from infer_v2 import prepare_image_v2


def measure(stage):
    torch.set_num_threads(1)
    torch.cuda.reset_peak_memory_stats()
    models = executable([stage])
    for row in rows_for("val", "names")[:17]:
        with Image.open(row["image"]) as image:
            prepared = prepare_image(image) if stage in STAGES[:3] else prepare_image_v2(image)
        run_prepared(models, [prepared], [prepared], "signature", 1)
    torch.cuda.synchronize()
    return {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES)
    args = parser.parse_args()
    if args.stage:
        print(json.dumps(measure(args.stage)))
        return
    verify_lock()
    results = {}
    for stage in STAGES:
        child = subprocess.check_output([sys.executable, str(Path(__file__).resolve()), "--stage", stage],
                                        text=True)
        results[stage] = json.loads(child)
    store(OUT/"deployment/validation_memory.json",
          {"evaluation_lock_sha256": sha(LOCK), "gpu": torch.cuda.get_device_name(),
           "sample": "first 17 rows of val_names; one image per request, isolated process per model",
           "sample_count": 17, "stages": results})


if __name__ == "__main__":
    main()
