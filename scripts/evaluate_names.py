"""Score the visually reviewed name subset with the public, deployed inference API."""
import argparse
import json
from pathlib import Path
import sys

from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from infer import DEFAULT_CHECKPOINT, load_predictor, predict_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('data/name_probe/test.jsonl'))
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output', type=Path, default=Path('artifacts/name_predictions.jsonl'))
    args = parser.parse_args()
    model = load_predictor(args.checkpoint)
    records = [json.loads(s) for s in args.manifest.read_text(encoding='utf-8').splitlines() if s]
    if not records:
        raise ValueError('Empty reviewed manifest')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8') as stream:
        for start in range(0, len(records), 16):
            rows = records[start:start+16]
            images = []
            for row in rows:
                with Image.open(row['image']) as image:
                    images.append(image.convert('L'))
            baseline = predict_batch(model, images, baseline=True)
            adapted = predict_batch(model, images)
            for row, before, after in zip(rows, baseline, adapted, strict=True):
                output = {k: row[k] for k in ('id', 'image', 'text', 'version', 'writer')}
                output.update(baseline=before, adapted=after)
                stream.write(json.dumps(output, ensure_ascii=False)+'\n')
    print(f'Saved {len(records)} pairs')

if __name__ == '__main__':
    main()
