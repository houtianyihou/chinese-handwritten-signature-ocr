"""Independently verify the prepared images, writer splits and exact text overlap."""
import json
import statistics
from collections import Counter
from pathlib import Path

from PIL import Image


def main():
    root = Path("data/processed")
    splits = {}
    for name in ("train", "val", "test"):
        with (root / f"{name}.jsonl").open(encoding="utf-8") as source:
            splits[name] = [json.loads(line) for line in source]
    writers = {name: {row["writer"] for row in rows} for name, rows in splits.items()}
    train_texts = {row["text"] for row in splits["train"]}
    train_chars = {ch for text in train_texts for ch in text}
    paths = set()
    results = {
        "text_overlap_definition":
            "Exact unmodified GBK-decoded Unicode line, including punctuation and U+FFFD positions.",
        "splits": {},
    }
    for name, rows in splits.items():
        other_writers = set.union(*(ids for group, ids in writers.items() if group != name))
        if writers[name] & other_writers:
            raise ValueError(f"writer overlap in {name}")
        unseen = Counter()
        for row in rows:
            path = Path(row["image"])
            if path in paths:
                raise ValueError(f"duplicate image path {path}")
            paths.add(path)
            with Image.open(path) as image:
                if image.size != (row["width"], row["height"]) or image.mode != "L":
                    raise ValueError(f"unexpected image dimensions or mode: {path}")
                image.verify()
            unseen.update(c for c in row["text"] if c not in train_chars)
        lengths = [len(row["text"]) for row in rows]
        chinese_short = [
            row for row in rows if 2 <= len(row["text"]) <= 4
            and all("\u4e00" <= char <= "\u9fff" for char in row["text"])
        ]
        results["splits"][name] = {
            "writers": len(writers[name]),
            "line_length_min_median_max": [min(lengths), statistics.median(lengths), max(lengths)],
            "natural_2_to_4_unified_cjk_lines": len(chinese_short),
            "distinct_line_texts": len({row["text"] for row in rows}),
            "lines": len(rows),
            "same_text_as_training_count": (
                sum(row["text"] in train_texts for row in rows) if name != "train" else None
            ),
            "characters_unseen_in_train": dict(unseen),
            "independent_png_crc_and_shape_check": len(rows),
        }
    target = root / "audit.json"
    target.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
