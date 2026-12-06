"""After evaluation lock, measure whether the V3/V4 geometry actually changes on every official line."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from sig_v4_protocol import COUNTS, ROOT, V4, LOCK, sha, store
from lock_sig_v4 import verify

sys.path.insert(0,str(ROOT))
from sig_preprocess import prepare_image_v2, _flatten_background, _ink_box
from sig_preprocess_v4 import prepare_image_v4


def height(a):
    gray, bg = _flatten_background(a,float(np.percentile(a,95)))
    info=_ink_box(gray,bg)
    return 0 if info is None else info[3]-info[1]


def compare(path):
    with Image.open(path) as im:
        old, new = prepare_image_v2(im), prepare_image_v4(im)
    return height(old),height(new),old.shape[1],new.shape[1],np.array_equal(old,new)


def main():
    verify()
    path=ROOT/"data/processed/test.jsonl"
    images=[json.loads(line)["image"] for line in path.read_text().splitlines()]
    assert len(images)==len(set(images))==COUNTS["lines"]
    old,new,joint=Counter(),Counter(),Counter()
    totals=Counter()
    examples=[]
    with ProcessPoolExecutor(4) as pool:
        for sample,(h3,h4,w3,w4,eq) in zip(images,pool.map(compare,images,chunksize=32),strict=True):
            old[h3]+=1;new[h4]+=1;joint[h3,h4]+=1
            totals["all"]+=1
            totals["identical_pixels"]+=int(eq)
            totals["identical_canvas_width"]+=int(w3==w4)
            totals["v3_shorter_ink"]+=int(h3<h4)
            totals["v3_taller_ink"]+=int(h3>h4)
            totals["same_ink_height"]+=int(h3==h4)
            totals["v3_at_most_25px"]+=int(h3<=25)
            totals["v3_at_most_25px_v4_at_least_35px"]+=int(h3<=25 and h4>=35)
            if h3<=25 and h4>=35:
                examples.append({"image":sample,"v3_ink_height":h3,"v4_ink_height":h4,"v3_canvas_width":w3,"v4_canvas_width":w4})
    out={"lock_sha256":sha(LOCK),"manifest_sha256":sha(path),"split":"official HWDB2 test",
         "definitions":"Height is the bounding height of connected foreground surviving the shared paper/foreground operator on the normalized image. Severe old shrinkage is defined here as old height <=25 px and new height >=35 px. No outcome or prediction was used.",
         "counts":dict(totals),"v3_ink_height_histogram":dict(sorted(old.items())),
         "v4_ink_height_histogram":dict(sorted(new.items())),"height_pairs":[[a,b,n] for (a,b),n in sorted(joint.items())],
         "severe_examples":examples}
    store(V4/"test/line_geometry.json",out)
    print(json.dumps(out["counts"]),flush=True)


if __name__=="__main__":
    main()
