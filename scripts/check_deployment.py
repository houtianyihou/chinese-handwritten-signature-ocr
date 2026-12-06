"""Check direct image inference against saved test predictions on a fixed sample."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from infer import load_predictor, predict_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', type=Path, default=Path('artifacts'))
    args = parser.parse_args()
    folder = args.artifacts
    rows = [json.loads(s) for s in (folder/'test_predictions.jsonl').read_text().splitlines()]
    model = load_predictor(folder/'model.pt')
    selected = []
    for version in sorted({r['version'] for r in rows}):
        candidates = [r for r in rows if r['version'] == version]
        by_image_hash = lambda r: hashlib.sha256(r['image'].encode()).digest()
        selected.extend(sorted(candidates, key=by_image_hash)[:16])
    images = []
    for row in selected:
        with Image.open(row['image']) as src:
            images.append(src.convert('L'))
    findings = {}
    for mode in ('baseline','adapted'):
        pred = predict_batch(model, images, baseline=(mode == 'baseline'))
        diffs = [{'image':r['image'], 'from_cache':r[mode], 'from_image':p}
                 for r,p in zip(selected,pred,strict=True) if r[mode] != p]
        findings[mode] = {'checked': len(selected), 'matches': len(selected) - len(diffs), 'differences':diffs}
    output = {'selection':'first 16 per version by ascending SHA-256 of relative image path',
              'device':str(model[2]), 'images':[r['image'] for r in selected], 'checks':findings}
    (folder/'deployment_check.json').write_text(json.dumps(output, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(findings,ensure_ascii=False))

if __name__ == '__main__':
    main()
