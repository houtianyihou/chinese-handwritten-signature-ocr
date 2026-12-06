"""Independently reconcile the mixed-model scores with the identical input manifests."""
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

OUT = Path("artifacts/hwdb12_mix")
MANIFESTS = {
    "test_hwdb2": "data/processed/test.jsonl",
    "test_hwdb1_short": "data/hwdb1/processed/test.jsonl",
    "test_hwdb1_single": "data/hwdb1/processed/test_single.jsonl",
    "test_name_probe": "data/name_probe/test.jsonl",
}

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def rows(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def identity(row):
    return tuple(row[k] for k in ("image", "text", "writer", "version"))

def summarize(values):
    writer_counts = defaultdict(lambda: np.zeros(6, dtype=np.int64))
    improved = regressed = 0
    for writer, ref, old, new in values:
        a, b = old == ref, new == ref
        improved += int(b and not a)
        regressed += int(a and not b)
        writer_counts[writer] += [1, len(ref), a, b,
                                  Levenshtein.distance(ref,old), Levenshtein.distance(ref,new)]
    counts = np.stack([writer_counts[k] for k in sorted(writer_counts)])
    n, chars, old_hits, new_hits, old_edits, new_edits = map(int, counts.sum(0))
    assert new_hits - old_hits == improved - regressed
    rng = np.random.default_rng(2026)
    drawn = rng.integers(len(counts), size=(2000,len(counts)))
    trials = counts[drawn].sum(axis=1)
    diff_accuracy = 100 * (trials[:,3] - trials[:,2]) / trials[:,0]
    diff_cer = 100 * (trials[:,5] - trials[:,4]) / trials[:,1]
    return {"samples":n, "reference_characters":chars, "writers":len(counts),
            "old_correct":old_hits, "new_correct":new_hits, "old_edits":old_edits, "new_edits":new_edits,
            "fixed":improved, "regressed":regressed, "delta_accuracy_pp":100*(new_hits-old_hits)/n,
            "delta_cer_pp":100*(new_edits-old_edits)/chars,
            "writer_bootstrap_delta_accuracy_95_pp":np.quantile(diff_accuracy, [.025,.975]).tolist(),
            "writer_bootstrap_delta_cer_95_pp":np.quantile(diff_cer, [.025,.975]).tolist()}

def check_manifest_predictions():
    formal = load(OUT/"eval_metrics.json")
    audited = {}
    for task, manifest in MANIFESTS.items():
        reference = rows(Path(manifest))
        predictions = rows(OUT / (task + "_predictions.jsonl"))
        assert [identity(r) for r in reference] == [identity(r) for r in predictions]
        assert len({r["image"] for r in reference}) == len(reference)
        group = summarize((r["version"]+"/"+r["writer"], r["text"], r["old"], r["new"])
                          for r in predictions)
        for mode in ("old","new"):
            m = formal[task]["all"][mode]
            assert (m["exact_lines"],m["edits"],m["lines"],m["reference_chars"]) == (
                group[mode+"_correct"],group[mode+"_edits"],group["samples"],group["reference_characters"])
        audited[task] = group
    return audited

def check_full_gnt():
    formal = load(OUT/"full_gnt.json")
    with gzip.open(OUT/"full_gnt_predictions.jsonl.gz","rt",encoding="utf-8") as f:
        def source():
            for line in f:
                version, member, _, label, old, new = json.loads(line)
                yield version+"/"+member, label, old, new
        stats = summarize(source())
    assert stats["samples"] == formal["groups"]["all"]["samples"]
    for mode in ("old","new"):
        assert formal["groups"]["all"][mode]["full_correct"] == stats[mode+"_correct"]
        assert formal["groups"]["all"][mode]["edits"] == stats[mode+"_edits"]
    return stats

def main():
    selection = load(OUT/"selection.json")
    history = load(OUT/"history.json")
    assert len(history) == 5
    for row in history:
        assert np.isclose(row["selection_score"],
                          (row["validation_lines"]["cer"] + row["validation_shorts"]["cer"])/2)
    assert selection["selected_epoch"] == min(history,key=lambda r:r["selection_score"])["epoch"]
    with (OUT/"model.pt").open("rb") as stream:
        assert selection["checkpoint_sha256"] == hashlib.file_digest(stream,"sha256").hexdigest()
    results = check_manifest_predictions()
    results["full_gnt"] = check_full_gnt()
    results["selection_epoch"] = selection["selected_epoch"]
    results["selection_sha256"] = selection["checkpoint_sha256"]
    (OUT/"experiment_audit.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    for task in (*MANIFESTS, "full_gnt"):
        g = results[task]
        print(f'{task}: old={g["old_correct"]}, new={g["new_correct"]}, n={g["samples"]}, '
              f'fixed={g["fixed"]}, regressed={g["regressed"]}')

if __name__ == "__main__":
    main()
