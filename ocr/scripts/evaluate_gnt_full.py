"""Score both recognizers on every record of the three official GNT test ZIPs.

Run 'cache' to extract frozen visual features, then 'score' after model selection.
Archives and per-writer feature files are kept on the training PC.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import inspect
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image
from rapidfuzz.distance import Levenshtein
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from infer import decode, image_groups, load_predictor, predict_batch, prepare_image
sys.path.insert(0, str(ROOT / 'scripts/hwdb1'))
from prepare_gnt import iter_glyphs, decode_tag


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def reader_sha256():
    source = inspect.getsource(iter_glyphs) + inspect.getsource(decode_tag)
    return hashlib.sha256(source.encode()).hexdigest()


def test_members(archive):
    with zipfile.ZipFile(archive) as bundle:
        members = sorted(m for m in bundle.namelist() if m.lower().endswith('.gnt'))
    if not members or len(members) != len({Path(m).stem for m in members}):
        raise ValueError(f'Unexpected GNT member directory in {archive}')
    return members


def load_writer(archive, member):
    with zipfile.ZipFile(archive) as bundle:
        blob = bundle.read(member)
    offsets, labels, images = [], [], []
    for offset, char, width, height, pixels in iter_glyphs(blob):
        image = Image.frombytes('L', (width, height), bytes(pixels))
        offsets.append(offset)
        labels.append(char)
        images.append(prepare_image(image))
    return np.asarray(offsets, dtype=np.int64), np.asarray(labels), images


@torch.inference_mode()
def cache_one(model, device, records, path, batch):
    offsets, labels, images = records
    vectors = [None] * len(labels)
    for idx, pixels, lengths in image_groups(images, batch):
        pixels = pixels.to(device).contiguous(memory_format=torch.channels_last)
        # The encoder emits FP16 on CUDA. This cast recovers those exact stored values.
        features = model.features(pixels).half().cpu().numpy()
        for j, (i, length) in enumerate(zip(idx, lengths)):
            vectors[i] = features[j, :length].copy()
    temp = path.with_suffix('.partial')
    with temp.open('wb') as handle:
        np.savez(handle, offsets=offsets, labels=labels,
                 lengths=np.asarray([len(v) for v in vectors], dtype=np.int16),
                 features=np.concatenate(vectors))
    temp.replace(path)
    return len(labels)


def cache_version(args, version, model, device):
    archive = args.raw / f'Gnt{version}Test.zip'
    directory = args.cache / version
    directory.mkdir(parents=True, exist_ok=True)
    members = test_members(archive)
    key = {'archive_sha256':sha256(archive), 'old_checkpoint_sha256':sha256(args.old),
           'infer_sha256':sha256(ROOT / 'infer.py'), 'device':str(device),
           'gnt_record_iterator_sha256':reader_sha256(),
           'members':members, 'batch':args.batch}
    receipt = directory / 'identity.json'
    if receipt.exists() and json.loads(receipt.read_text()) != key:
        raise ValueError('Cache inputs changed. Provide a fresh --cache directory.')
    receipt.write_text(json.dumps(key, indent=2)+'\n')
    pending = [m for m in members if not (directory/(Path(m).stem+'.npz')).exists()]
    print(f'{version}: {len(pending)}/{len(members)} writers pending', flush=True)
    # Bound preprocessed images in memory to one writer per worker plus one on GPU.
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {}
        for i in range(min(len(pending), args.workers)):
            futures[i] = pool.submit(load_writer, archive, pending[i])
        seen = 0
        for i, member in enumerate(pending):
            rows = futures.pop(i).result()
            j = i + args.workers
            if j < len(pending):
                futures[j] = pool.submit(load_writer, archive, pending[j])
            seen += cache_one(model, device, rows, directory/(Path(member).stem+'.npz'), args.batch)
            if (i+1) % 8 == 0 or i+1 == len(pending):
                print(f'{version} cached {i+1}/{len(pending)} writers, {seen} glyphs', flush=True)


@torch.inference_mode()
def infer_cached(model, chars, device, features, lengths):
    seq = np.zeros((len(lengths), max(lengths), features.shape[-1]), dtype=np.float32)
    cursor = 0
    for i, size in enumerate(lengths):
        seq[i, :size] = features[cursor:cursor+size]
        cursor += size
    values = torch.from_numpy(seq).to(device)
    size_tensor = torch.as_tensor(lengths, dtype=torch.long, device=device)
    adapted = model.adapt(values, size_tensor)
    # The frozen head is framewise. Only its winning symbol is used by greedy CTC.
    flat = adapted.reshape(-1, adapted.shape[-1])
    ids = torch.cat([model.base.head.head(chunk).argmax(-1) for chunk in flat.split(384)])
    return decode(ids.reshape(adapted.shape[:2]).cpu().tolist(), lengths, chars)


def add_score(bucket, target, old, new):
    bucket[0] += 1
    bucket[1] += old == target
    bucket[2] += new == target
    bucket[3] += Levenshtein.distance(old, target)
    bucket[4] += Levenshtein.distance(new, target)
    bucket[5] += len(target)


def scores(counts):
    n, ok_old, ok_new, e_old, e_new, characters = counts
    return {'samples':n, 'reference_characters':characters,
            'old':{'full_correct':ok_old, 'accuracy':ok_old/n, 'edits':e_old, 'cer':e_old/characters},
            'new':{'full_correct':ok_new, 'accuracy':ok_new/n, 'edits':e_new, 'cer':e_new/characters},
            }


def direct_check(archive, member, expected, predictors):
    with zipfile.ZipFile(archive) as source:
        blob = source.read(member)
    images, matches = [], []
    for offset, reference, width, height, pixels in iter_glyphs(blob):
        if offset in expected:
            assert reference == expected[offset][0]
            images.append(Image.frombytes('L', (width,height), bytes(pixels)))
            matches.append(expected[offset])
    assert len(matches) == len(expected)
    checks = []
    for column, predictor in enumerate(predictors, start=1):
        predictions = predict_batch(predictor, images)
        checks.append(sum(r[column] == pred for r, pred in zip(matches, predictions, strict=True)))
    return {'checked_per_model':len(matches), 'old_matches':checks[0], 'new_matches':checks[1]}


def evaluate(args, models, chars, device):
    partitions = defaultdict(lambda:[0]*6)
    vocabulary = set(chars[1:])
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out/'full_gnt_predictions.jsonl.gz'
    temp = path.with_suffix('.partial.gz')
    writer_scores = {}
    deployment = {}
    with gzip.open(temp, 'wt', encoding='utf-8', compresslevel=2) as target_file:
        for version in args.versions:
            members = test_members(args.raw / f'Gnt{version}Test.zip')
            directory = args.cache / version
            receipt = json.loads((directory/'identity.json').read_text())
            assert receipt['members'] == members and receipt['old_checkpoint_sha256'] == sha256(args.old)
            assert receipt['infer_sha256'] == sha256(ROOT / 'infer.py')
            assert receipt['gnt_record_iterator_sha256'] == reader_sha256()
            assert receipt['archive_sha256'] == sha256(args.raw / f'Gnt{version}Test.zip')
            audit_members = set(sorted(members, key=lambda name: hashlib.sha256(name.encode()).digest())[:4])
            for member in members:
                writer = Path(member).stem
                count = [0]*6
                with np.load(directory/(writer+'.npz'), allow_pickle=False) as data:
                    y, sizes, offsets, feat = (data[k] for k in ('labels','lengths','offsets','features'))
                assert len(y) == len(sizes) == len(offsets) and int(sizes.sum()) == len(feat)
                pos = 0
                audit_indices = {0, len(y)//3, 2*len(y)//3, len(y)-1} if member in audit_members else set()
                expected = {}
                for start in range(0, len(y), args.batch):
                    lengths = sizes[start:start+args.batch].astype(int).tolist()
                    end = pos + sum(lengths)
                    before, after = [infer_cached(m, chars, device, feat[pos:end], lengths) for m in models]
                    pos = end
                    for k, (old, new) in enumerate(zip(before, after)):
                        ref = str(y[start+k])
                        if start+k in audit_indices:
                            expected[int(offsets[start+k])] = (ref, old, new)
                        groups = ['all',f'HWDB{version}',
                                  'han' if len(ref)==1 and '\u4e00'<=ref<='\u9fff' else 'other',
                                  'in_vocab' if ref in vocabulary else 'out_of_vocab']
                        if ref == '\ufffd':
                            groups.append('unreadable_reference')
                        else:
                            groups.extend(['readable_reference', f'HWDB{version}_readable_reference'])
                        for group in groups:
                            add_score(partitions[group], ref, old, new)
                        add_score(count, ref, old, new)
                        rec = [version, writer, int(offsets[start+k]), ref, old, new]
                        target_file.write(json.dumps(rec, ensure_ascii=False, separators=(',',':'))+'\n')
                if expected:
                    deployment[version+'/'+writer] = direct_check(
                        args.raw / f'Gnt{version}Test.zip', member, expected,
                        [(model, chars, device) for model in models])
                writer_scores[version+'/'+writer] = scores(count)
            print(f'Finished HWDB{version} all {len(members)} writers', flush=True)
    temp.replace(path)
    summary = {'groups':{k:scores(v) for k,v in partitions.items()},
               'writer_count':len(writer_scores), 'writers':writer_scores,
               'deployment_spotcheck':deployment,
               'schema':['version','gnt_stem','offset','reference','old','new'],
               'old_checkpoint_sha256':sha256(args.old), 'new_checkpoint_sha256':sha256(args.new),
               'predictions_sha256':sha256(path)}
    receipt = args.out/'full_gnt.json'
    receipt.write_text(json.dumps(summary, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps(summary['groups'], ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['cache', 'score'])
    parser.add_argument('--versions', nargs='+', choices=['1.0','1.1','1.2'], default=['1.0','1.1','1.2'])
    parser.add_argument('--raw', type=Path, default=Path('data/hwdb1/raw'))
    parser.add_argument('--cache', type=Path, default=Path('data/hwdb1/full_test_features'))
    parser.add_argument('--out', type=Path, default=Path('artifacts/hwdb12_mix'))
    parser.add_argument('--old', type=Path, default=Path('artifacts/model.pt'))
    parser.add_argument('--new', type=Path, default=Path('artifacts/hwdb12_mix/model.pt'))
    parser.add_argument('--batch', type=int, default=96)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    old, chars, device = load_predictor(args.old,'cuda')
    if args.mode == 'cache':
        for version in args.versions:
            cache_version(args, version, old, device)
    else:
        selection = json.loads((args.new.parent / 'selection.json').read_text())
        if sha256(args.new) != selection['checkpoint_sha256']:
            raise ValueError('New checkpoint differs from validation selection')
        new, new_chars, _ = load_predictor(args.new,'cuda')
        assert chars == new_chars
        # Cached activations are reusable only if the actual feature extractors match.
        for (name, value), (name2, value2) in zip(old.base.state_dict().items(), new.base.state_dict().items(), strict=True):
            if name != name2 or not torch.equal(value, value2):
                raise ValueError(f'Incompatible frozen backbone or head: {name}, {name2}')
        evaluate(args, [old, new], chars, device)


if __name__ == '__main__':
    main()
