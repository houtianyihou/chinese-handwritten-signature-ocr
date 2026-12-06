"""Geometry regression checks using constructed marks and official training glyphs only."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageFilter, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sig_preprocess import _flatten_background, _ink_box, prepare_image_v2
from sig_preprocess_v4 import prepare_image_v4
from sig_v2_glyphs import Glyphs, index_records, load_roster, rng_for, save_json, vocab

OUT = Path("artifacts/sig_v4/data")
WORDS = ("金兴", "方凡", "毛之望月", "我们在学习毛笔书法和古代汉语")


def measure(image):
    gray = np.asarray(image.convert("L"))
    gray, paper = _flatten_background(gray, float(np.percentile(gray, 95)))
    x0, y0, x1, y1, _ = _ink_box(gray, paper)
    return x1 - x0, y1 - y0


def verify(image, name, flat=False):
    iw, ih = measure(image)
    v4 = prepare_image_v4(image)
    v3 = prepare_image_v2(image)
    w, h = measure(Image.fromarray(v4))
    expected_h = 10 if flat else 38
    factor = (9.5 / ih) if flat else (38 / ih)
    assert v4.dtype == np.uint8 and v4.shape == (48, 20 + round(iw * factor)), (name, iw, ih, v4.shape)
    assert (v4[:, :10] == 255).all() and (v4[:, -10:] == 255).all()
    assert (v4[:(48 - expected_h) // 2] == 255).all()
    assert (v4[(48 - expected_h) // 2 + expected_h:] == 255).all()
    assert h == expected_h, (name, h, expected_h)
    return {"label": name, "input_ink_wh": [iw, ih], "v3_canvas_wh": list(v3.shape[::-1]),
            "v3_ink_wh": list(measure(Image.fromarray(v3))), "v4_canvas_wh": list(v4.shape[::-1]),
            "v4_ink_wh": [w, h], "expected_ink_height": expected_h}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = [verify(Image.new("L", (50, 7), 0), "一（7×50 实心横画）", True)]
    # These cases vary each predicate of the three-way gate independently.
    for name, mask in (
        ("大于168像素的单横", np.ones((18, 169), bool)),
        ("宽高比低于3.2的粗字", np.ones((19, 60), bool)),
        ("多个分离部件", np.tile([True] * 15 + [False] * 4, (12, 4))),
        ("多游程的二横", np.tile([True] * 6 + [False] * 3 + [True] * 6, (100, 1)).T),
    ):
        a = Image.fromarray(np.where(mask, 0, 255).astype(np.uint8))
        results.append(verify(a, name))
    train, _ = load_roster("train")
    alphabet = set("".join(WORDS))
    for writer, info in sorted(train.items()):
        rec = index_records(info, vocab())
        if alphabet <= rec.keys():
            break
    else:
        raise RuntimeError("No training author supplies all regression glyphs")
    glyphs = Glyphs(info, rec)
    for text in WORDS:
        rng = rng_for("v4-geometry-only", text)
        parts = [glyphs.original(c, rng)[0] for c in text]
        image = Image.new("L", (sum(x.width + 3 for x in parts) + 8, max(x.height for x in parts) + 8), 255)
        x = 4
        for part in parts:
            image.paste(part, (x, 4)); x += part.width + 3
        results.append(verify(image, text))
        # Thicken the same independent development glyphs to recreate the vertical-run failure.
        # The wide minimum filter models a heavier pen; the extra margin prevents clipping.
        heavy = ImageOps.expand(image, 14, fill=255).filter(ImageFilter.MinFilter(23))
        thick = verify(heavy, text + "（训练字形合成粗笔）")
        assert thick["v3_ink_wh"][1] < 38
        results.append(thick)
    assert (prepare_image_v4(Image.new("L", (95, 12), 255)) == 255).all()
    save_json(OUT / "preprocessing_checks.json",
              {"source": "synthetic strokes and independently assembled same-writer training GNT crops",
               "writer": writer, "archive": info["source_archive"], "member": info["source_member"],
               "negative_controls_passed": True, "cases": results})
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
