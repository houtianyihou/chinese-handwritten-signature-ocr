"""Recompute paired, strict OCR scores from per-image predictions, grouping by writer."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein


def summarize(rows, resamples=2000):
    """Rows must use the same reference transcription for both recognizers."""
    by_writer = defaultdict(lambda: np.zeros(6, dtype=np.int64))
    for row in rows:
        target = row['text']
        trained = row['adapted']
        base = row['baseline']
        by_writer[(row['version'], row['writer'])] += [
            len(target), 1, Levenshtein.distance(target, base),
            Levenshtein.distance(target, trained), target == base, target == trained,
        ]
    if not by_writer:
        return None
    counts = np.stack([by_writer[k] for k in sorted(by_writer)])
    chars, lines, e0, e1, ok0, ok1 = map(int, counts.sum(0))
    rng = np.random.default_rng(2026)
    # In each replicate the same sampled writers contribute both paired predictions.
    drawn = rng.integers(len(counts), size=(resamples, len(counts)))
    batches = counts[drawn].sum(axis=1)
    changes = 100 * (batches[:, 3] - batches[:, 2]) / batches[:, 0]
    return {
        'writers': len(counts), 'samples': lines, 'characters': chars,
        'baseline': {'edits': e0, 'correct': ok0, 'cer': e0/chars, 'exact': ok0/lines},
        'adapted': {'edits': e1, 'correct': ok1, 'cer': e1/chars, 'exact': ok1/lines},
        'delta_cer_pp': 100*(e1-e0)/chars,
        'delta_cer_writer_bootstrap_95_pp': np.quantile(changes, [.025, .975]).tolist(),
    }

def read_rows(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]

def score_file(predictions, manifest=None, training_manifest=None):
    rows = read_rows(predictions)
    if not rows or len({r['image'] for r in rows}) != len(rows):
        raise ValueError('Expected one prediction pair per unique image')
    if manifest:
        keys = ['text','writer','version']
        truth = {r['image']: tuple(r[k] for k in keys) for r in read_rows(manifest)}
        preds = {r['image']: tuple(r[k] for k in keys) for r in rows}
        if truth != preds:
            raise ValueError('Prediction coverage or labels differ from evaluation manifest')
    groups = {'all': rows}
    for v in sorted({r['version'] for r in rows}):
        groups[f'version_{v}'] = [r for r in rows if r['version'] == v]
    groups['native_length_2_to_4'] = [r for r in rows if 2 <= len(r['text']) <= 4]
    for n in (2, 3, 4):
        groups[f'length_{n}'] = [r for r in rows if len(r['text']) == n]
    groups['has_unreadable_reference_code'] = [r for r in rows if '�' in r['text']]
    groups['fully_decoded_reference'] = [r for r in rows if '�' not in r['text']]
    if training_manifest:
        known = {r['text'] for r in read_rows(training_manifest)}
        groups['transcript_in_train_split'] = [r for r in rows if r['text'] in known]
        groups['transcript_absent_from_train_split'] = [r for r in rows if r['text'] not in known]
    return {k: summarize(g) for k, g in groups.items() if g}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--manifest', type=Path, help='Require exact agreement in paths, labels, writers and versions')
    parser.add_argument('--training-manifest', type=Path,
                        help='Group by exact reference text presence in the train split')
    args = parser.parse_args()
    result = score_file(args.predictions, args.manifest, args.training_manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result['all'], ensure_ascii=False))

if __name__ == '__main__':
    main()
