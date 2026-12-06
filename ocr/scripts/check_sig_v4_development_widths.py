"""Measure the V4 normalizer's natural width over train/validation HWDB2 only."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sig_preprocess_v4 import prepare_image_v4
from sig_v2_glyphs import save_json, sha_path


def size(path):
    with Image.open(path) as im:
        return prepare_image_v4(im).shape[1]


def main():
    groups = {}
    with ProcessPoolExecutor(6) as pool:
        for role in ("train", "val"):
            path = Path(f"data/processed/{role}.jsonl")
            images = [json.loads(line)["image"] for line in path.read_text().splitlines()]
            widths = list(pool.map(size, images, chunksize=32))
            groups[role] = {"n":len(widths), "max_px":max(widths), "p99_px":float(np.percentile(widths,99)),
                            "over_3200_px":sum(w > 3200 for w in widths), "manifest_sha256":sha_path(path)}
    save_json(Path("artifacts/sig_v4/data/development_widths.json"), groups)
    print(json.dumps(groups))


if __name__ == "__main__":
    main()
