"""Compare two selected checkpoints on the same 17 locked MSDS figure crops."""
import argparse
import hashlib
import io
import json
import platform
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CONFIG = ROOT / "configs/msds_public_figures"
LOCKS = {
    "reference.json": "77af04bfd8281c1e6f431795d6f8343a9f9a9fe6f8bafcd81f5a6f9825ca2799",
    "provenance.json": "c0d128187220a8b339414ca02876ffbabe0a47327eb5abc22d09fd7b0791b5ed",
    "predictions.jsonl": "d7fd31d5248b76dc6c94e695e160b23066703e9495df67d654b9ebc831ae1f5c",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: expected {expected}, got {actual}")


def load_inputs(source_dir, prepare):
    for filename, expected in LOCKS.items():
        verify(digest((CONFIG / filename).read_bytes()), expected, filename)
    prior = json.loads((CONFIG / "provenance.json").read_text())
    figures = {row["figure"]: row["row_texts"]
               for row in json.loads((CONFIG / "reference.json").read_text())["figures"]}
    expected_predictions = {row["id"]: row for row in map(
        json.loads, (CONFIG / "predictions.jsonl").read_text().splitlines()
    )}
    rasters = {}
    for source, record in prior["sources"].items():
        path = source_dir / ("gui.png" if source == "gui" else source + ".jpg")
        raw = path.read_bytes()
        verify(digest(raw), record.get("original_jpeg_sha256", record["source_sha256"]), source)
        with Image.open(io.BytesIO(raw)) as image:
            rasters[source] = image.convert("RGB")
    crop_dir = source_dir / "crops"
    if prepare:
        crop_dir.mkdir(parents=True, exist_ok=True)
    images, rows = [], []
    for record in prior["records"]:
        key, source = record["id"], record["source"]
        crop = rasters[source].crop(record["bbox_xyxy"])
        verify(list(crop.size), record["crop_size"], key + " size")
        verify(digest(crop.tobytes()), record["raw_rgb_sha256"], key + " RGB")
        path = crop_dir / (key + ".png")
        if prepare:
            buf = io.BytesIO()
            crop.save(buf, format="PNG", compress_level=4)
            verify(digest(buf.getvalue()), record["png_sha256"], key + " encoded PNG")
            path.write_bytes(buf.getvalue())
        png = path.read_bytes()
        verify(digest(png), record["png_sha256"], key + " PNG file")
        with Image.open(io.BytesIO(png)) as saved:
            image = saved.convert("RGB")
        verify(digest(image.tobytes()), record["raw_rgb_sha256"], key + " decoded PNG")
        verify(expected_predictions[key]["png_sha256"], record["png_sha256"], key + " old input")
        if source == "gui":
            text = figures["repository-gui"][0]
        else:
            figure = "main-page5-fig3" if source == "paper_fig3" else "supp-page4-fig3"
            text = figures[figure][record["row"] - 1]
        rows.append({k: record[k] for k in ("id", "source", "session", "kind", "png_sha256")})
        rows[-1].update(reference=text, previous_logged=expected_predictions[key]["adapted"])
        images.append(image)
    verify(len(rows), 17, "crop count")
    verify(len({row["png_sha256"] for row in rows}), 17, "unique PNGs")
    return prior, rows, images


def score(rows):
    from rapidfuzz.distance import Levenshtein

    n = len(rows)
    chars = sum(len(row["reference"]) for row in rows)
    result = {"n": n, "reference_characters": chars}
    for name in ("previous", "new"):
        exact = sum(row[name] == row["reference"] for row in rows)
        edits = sum(Levenshtein.distance(row[name], row["reference"]) for row in rows)
        result[name] = {"exact": exact, "accuracy": exact / n, "edits": edits, "cer": edits / chars}
    result["gained_exact"] = [row["id"] for row in rows
                              if row["previous"] != row["reference"] == row["new"]]
    result["lost_exact"] = [row["id"] for row in rows
                            if row["previous"] == row["reference"] != row["new"]]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=ROOT / "data/msds_public_figure")
    parser.add_argument("--previous", type=Path, default=ROOT / "artifacts/model.pt")
    parser.add_argument("--new", type=Path, default=ROOT / "artifacts/hwdb12_mix/model.pt")
    parser.add_argument("--selection", type=Path, default=ROOT / "artifacts/hwdb12_mix/selection.json")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/hwdb12_mix/msds")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--verify-inputs", action="store_true", help="Only check original PNG and RGB hashes")
    parser.add_argument("--prepare-crops", action="store_true",
                        help="Write byte-identical original PNGs using Pillow 11.3 and zlib-ng, then stop")
    args = parser.parse_args()
    prior, rows, images = load_inputs(args.sources, prepare=args.prepare_crops)
    if args.verify_inputs or args.prepare_crops:
        print("Verified 17 original RGB and PNG hashes, 3 source rasters and all 3 locked records.")
        return
    import torch
    import transformers
    from infer import load_predictor, predict_batch

    selection = json.loads(args.selection.read_text())
    previous_sha = digest(args.previous.read_bytes())
    new_sha = digest(args.new.read_bytes())
    verify(previous_sha, prior["checkpoint_sha256"], "previous checkpoint")
    verify(new_sha, selection["checkpoint_sha256"], "new checkpoint selection")
    for tag, path in (("previous", args.previous), ("new", args.new)):
        predictor = load_predictor(path, device=args.device)
        predictions = predict_batch(predictor, images)
        verify(len(predictions), len(rows), tag + " prediction count")
        for row, text in zip(rows, predictions):
            row[tag] = text
            if tag == "previous":
                verify(text, row["previous_logged"], row["id"] + " previous prediction")
        del predictor
    groups = {
        "all_public_examples": rows,
        "paper_figures": [row for row in rows if row["source"] != "gui"],
        "paper_genuine": [row for row in rows if row["kind"] == "genuine"],
        "paper_skilled_imitation": [row for row in rows if row["kind"] == "skilled_forgery"],
        "gui_printed_reference": [row for row in rows if row["source"] == "gui"],
    }
    results = {
        "model_sha256": {"previous": previous_sha, "new": new_sha},
        "reference_sha256": LOCKS["reference.json"],
        "provenance_sha256": LOCKS["provenance.json"],
        "selection_sha256": digest(args.selection.read_bytes()),
        "verified_unique_crop_hashes": len(rows),
        "reproduced_previous_predictions": len(rows),
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
        "versions": {"python": platform.python_version(), "torch": str(torch.__version__),
                     "transformers": transformers.__version__, "pillow": Image.__version__},
        "groups": {name: score(group) for name, group in groups.items()},
        "by_reference": {name: score([row for row in rows if row["reference"] == name])
                         for name in sorted({row["reference"] for row in rows})},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    (args.out / "predictions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    )
    print(json.dumps(results["groups"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
