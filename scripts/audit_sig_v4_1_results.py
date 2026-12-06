"""Check released V4.1 metrics using both versions' paired raw predictions and individual timings."""
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
from rapidfuzz.distance import Levenshtein


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/sig_v4_1'
OLD = ROOT / 'artifacts/sig_v4'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def writer_counts(task, methods, cases):
    groups = {}
    files = sorted((OUT / 'test' / task).glob('*.jsonl.gz'))
    old_dir = OLD / 'test' / task
    assert {path.name for path in files} == {path.name for path in old_dir.glob('*.jsonl.gz')}
    for current in files:
        previous = old_dir / current.name
        for path in (previous, current):
            assert digest(path) == read(path.with_suffix('').with_suffix('.json'))['predictions_sha256']
        with gzip.open(previous, 'rt', encoding='utf-8') as old, gzip.open(current, 'rt', encoding='utf-8') as new:
            for a, b in zip(map(json.loads, old), map(json.loads, new), strict=True):
                assert a[:3] == b[:3]
                source, writer, target = a[:3]
                estimates = a[3:] + b[3:]
                assert len(estimates) == len(methods)
                if writer not in groups:
                    groups[writer] = [[0, 0, 0, 0] for _ in methods]
                for result, counts in zip(estimates, groups[writer], strict=True):
                    counts[0] += 1
                    counts[1] += len(target)
                    counts[2] += result == target
                    counts[3] += Levenshtein.distance(target, result)
                if cases:
                    row = cases[source]
                    assert (target, writer) == (row['text'], row['writer'])
                    assert [row[key] for key in methods] == estimates
    return np.array([groups[k] for k in sorted(groups)]), len(files)


def check_intervals(grouped, methods, published):
    assert len(grouped) == published['clusters']
    total = grouped.sum(axis=0)
    fractions = 100 * total[:, 2:] / total[:, :2]
    # Draw cluster indices explicitly. The production calculation uses a count matrix.
    draws = np.random.default_rng(2026).integers(len(grouped), size=(2000, len(grouped)))
    simulated_totals = grouped[draws].sum(axis=1)
    simulated_rates = 100 * simulated_totals[:, :, 2:] / simulated_totals[:, :, :2]
    for i, method in enumerate(methods):
        result = published['models'][method]
        assert total[i].tolist() == [result[k] for k in ('images', 'chars', 'correct', 'edits')]
        np.testing.assert_allclose(fractions[i], [100 * result['exact_rate'], 100 * result['cer']])
        intervals = np.quantile(simulated_rates[:, i, :], [.025, .975], axis=0).T
        np.testing.assert_allclose(intervals, [result['exact95_pct'], result['cer95_pct']])
        for j, control in enumerate(methods):
            comparison = result['paired_vs'][control]
            observed = fractions[i] - fractions[j]
            sampled = simulated_rates[:, i, :] - simulated_rates[:, j, :]
            expected = np.vstack((observed, np.quantile(sampled, [.025, .975], axis=0))).T
            np.testing.assert_allclose(expected, [comparison['exact_delta_pp'], comparison['cer_delta_pp']], atol=1e-10)
    return int(total[0, 0])


def check_latency(task, n_images, old_latency, current_latency):
    data = current_latency['tasks'][task]
    old = old_latency['tasks'][task]
    assert data['source_ids'] == old['source_ids'] and data['samples'] == min(50, n_images)
    count = 0
    for values in data['methods'].values():
        times = np.array(values['values_ms'])
        assert len(times) == values['n'] == data['samples'] * data['repeats']
        np.testing.assert_allclose([times.mean(), *np.percentile(times, [50, 95])],
                                   [values[key] for key in ('mean_ms', 'p50_ms', 'p95_ms')])
        count += len(times)
    return count


def offline_test():
    with tempfile.TemporaryDirectory() as directory, zipfile.ZipFile(OUT / 'offline_recompute.zip') as archive:
        assert archive.testzip() is None
        for name in ('recompute_sig_v4_1.py', 'writer_counts.json', 'summary.json'):
            archive.extract(name, directory)
        result = subprocess.run([sys.executable, 'recompute_sig_v4_1.py', '--input', 'writer_counts.json',
                                 '--check', 'summary.json'], cwd=directory, capture_output=True, text=True, check=True)
        return result.stdout.strip()


def main():
    summary = read(OUT / 'test/summary.json')
    latency = read(OUT / 'benchmark/latency.json')
    old_latency = read(OLD / 'benchmark/latency.json')
    cases = read(OUT / 'test/signature_cases.json')
    decisions = read(OUT / 'test/signature_decisions.json')
    markdown_path = OUT / 'ABLATION_SUMMARY.md'
    markdown = markdown_path.read_text(encoding='utf-8')
    methods = summary['historical_methods'] + summary['methods']
    lock_hash = digest(OUT / 'protocol/evaluation_lock.json')
    assert lock_hash == summary['lock_sha256'] == latency['lock_sha256'] == decisions['lock_sha256']
    assert latency['gpu'] == old_latency['gpu']
    tasks = {}
    trace_count = 0
    for task, domain in summary['tasks'].items():
        case_index = {row['image']: row for row in cases.get(task, [])}
        writers, shards = writer_counts(task, methods, case_index)
        count = check_intervals(writers, methods, domain)
        times = check_latency(task, count, old_latency, latency)
        tasks[task] = dict(images=count, clusters=len(writers), paired_shards=shards,
                           directed_comparisons=len(methods)**2, raw_singleton_times=times)
        for row, decision in zip(cases.get(task, []), decisions.get(task, []), strict=True):
            assert row['image'] == decision['image']
            for method, payload in decision['decoders'].items():
                assert payload['text'] == payload['candidates'][0]['text'] == row[method]
                trace_count += 1
            assert f"\n| {Path(row['image']).stem} |" in markdown
    for link in re.findall(r'\]\(([^)]+)\)', markdown):
        assert (OUT / link).is_file(), link
    assert sum(q['images'] for q in tasks.values()) == 792430
    assert sum(q['raw_singleton_times'] for q in tasks.values()) == 3870
    assert sum(map(len, cases.values())) == 58 and trace_count == 174
    receipt = dict(lock_sha256=lock_hash, summary_sha256=digest(OUT / 'test/summary.json'),
                   report_sha256=digest(markdown_path), offline_zip_sha256=digest(OUT / 'offline_recompute.zip'),
                   latency_sha256=digest(OUT / 'benchmark/latency.json'), cases=58,
                   debug_top1_joins=trace_count, draws=2000, tasks=tasks, offline_run=offline_test())
    target = OUT / 'protocol/final_audit.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(target)
    print(target, digest(target))


if __name__ == '__main__':
    main()
