"""Reconcile all identically paired V4/V3 predictions, then bootstrap author-level statistics."""
from collections import Counter, defaultdict
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
from rapidfuzz.distance import Levenshtein
from eval_sig_v4 import EVAL, gnt_jobs, test_rows
from lock_sig_v4 import verify
from sig_v4_protocol import LOCK, METHODS, PLAN, ROOT, COUNTS, read, sha, store

PREVIOUS = ("greedy", "beam", "best_of_8", "best_of_16")
ALL = tuple("v3_" + x for x in PREVIOUS) + METHODS
V3 = ROOT / "artifacts/sig_v3"
VECTOR = ("images", "chars", "correct", "edits")
OUTCOME = ("exact", "empty", "shorter", "equal_length_wrong", "longer")


def vectors():
    return {m: np.zeros(4, dtype=np.int64) for m in ALL}


def stats(v):
    n, chars, ok, edits = map(int,v)
    return {"images":n, "chars":chars, "correct":ok, "edits":edits, "exact_rate":ok/n, "cer":edits/chars}


def interval(values):
    return np.quantile(values, (.025, .975)).tolist()


def clustered(groups, n, task, old):
    ids = sorted(groups)
    cfg = PLAN["bootstrap"]
    indices = np.random.default_rng(cfg["seed"]).integers(len(ids), size=(cfg["draws"],len(ids)))
    estimates = {}
    draws = {}
    for m in ALL:
        data = np.asarray([groups[w][m] for w in ids])
        point = stats(data.sum(axis=0))
        assert point["images"] == n
        if m.startswith("v3_"):
            other = old["tasks"][task]["models"][m[3:]]
            assert all(point[k] == other[k] for k in VECTOR)
        resamples = data[indices].sum(axis=1)
        rates = 100 * resamples[:,2] / resamples[:,0]
        cers = 100 * resamples[:,3] / resamples[:,1]
        draws[m] = (rates, cers)
        estimates[m] = {**point, "exact95_pct":interval(rates), "cer95_pct":interval(cers)}
    for m in ALL:
        comp = {}
        for c in ALL:
            comp[c] = {
                "exact_delta_pp":[100*(estimates[m]["exact_rate"]-estimates[c]["exact_rate"]),*interval(draws[m][0]-draws[c][0])],
                "cer_delta_pp":[100*(estimates[m]["cer"]-estimates[c]["cer"]),*interval(draws[m][1]-draws[c][1])],
            }
        estimates[m]["paired_vs"] = comp
    return {"clusters":len(ids), "cluster_unit":"reference_name" if task=="msds" else "writer", "models":estimates}


def official_gnt(job):
    """Read only headers and reference tags of the official release, including zero-size records."""
    from hwdb1.prepare_gnt import iter_glyphs
    key, writer, archive, member = job
    with zipfile.ZipFile(archive) as z:
        raw = z.read(member)
    rows = []
    skipped = 0
    for offset, char, w, h, _ in iter_glyphs(raw, include_empty=True):
        if w and h:
            assert len(char) == 1 and char != "\ufffd"
            rows.append((offset,writer,char,None))
        else:
            skipped += 1
    return rows, skipped


def check_shard(path, signature):
    meta = read(path)
    gz = path.with_suffix(".jsonl.gz")
    assert meta["lock_sha256"] == signature and sha(gz) == meta["predictions_sha256"]
    return gz, meta


def add_in_place(dst, src):
    for m, v in src.items():
        dst[m] += v


def outcome(ref, pred):
    if ref == pred:
        return "exact"
    if not pred:
        return "empty"
    if len(pred) == len(ref):
        return "equal_length_wrong"
    return "shorter" if len(pred) < len(ref) else "longer"


def geometry(path):
    from sig_preprocess import prepare_image_v2, _flatten_background, _ink_box
    from sig_preprocess_v4 import prepare_image_v4
    stats = {}
    arrays = []
    with Image.open(path) as image:
        for label, operator in (("v3",prepare_image_v2),("v4",prepare_image_v4)):
            array = operator(image)
            arrays.append(array)
            gray, background = _flatten_background(array, float(np.percentile(array,95)))
            bounds = _ink_box(gray, background)
            shape = [bounds[2]-bounds[0],bounds[3]-bounds[1]] if bounds is not None else [0,0]
            stats[label] = {"canvas_width":array.shape[1], "ink_wh":shape}
    stats["all_pixels_equal"] = bool(np.array_equal(*arrays))
    return stats


def ingest(task, cases, by_kind, by_version, signatures, prev, jobs):
    rosters = {}
    directories = (EVAL / task, V3 / "test" / task)
    for d in directories:
        rosters[d] = {p.stem:p for p in d.glob("*.json")}
    v4, v3 = (rosters[d] for d in directories)
    refs = None if task == "full_gnt" else test_rows(task)
    expected = set(jobs) if refs is None else {f"{i:06}" for i in range(0,len(refs),256)}
    assert set(v4) == set(v3) == expected
    groups = defaultdict(vectors)
    lengths = {m:Counter() for m in ALL}
    exits = Counter()
    skipped = 0
    fast_audited = 0
    for key in sorted(v4):
        gz4, m4 = check_shard(v4[key], signatures["v4"])
        gz3, m3 = check_shard(v3[key], signatures["v3"])
        assert m4["images"] == m3["images"]
        if refs is None:
            job = jobs[key]
            assert m4["member"] == m3["member"] == job[3]
            assert Path(m4["archive"]).name == Path(m3["archive"]).name == Path(job[2]).name
            official, empty = official_gnt(job)
            assert empty == m4["empty"] == m3["empty"]
            skipped += empty
        else:
            start = int(key)
            official = [(r["image"],str(r["writer"]),r["text"],r.get("kind")) for r in refs[start:start+256]]
        assert len(official) == m4["images"]
        local = defaultdict(vectors)
        with ExitStack() as stack:
            fp4, fp3 = [stack.enter_context(gzip.open(g,"rt",encoding="utf-8")) for g in (gz4,gz3)]
            for reference, new, old in zip(official,map(json.loads,fp4),map(json.loads,fp3),strict=True):
                src, writer, ref, kind = reference
                assert list(reference[:3]) == new[:3] == old[:3]
                ps = dict(zip(ALL,old[3:]+new[3:],strict=True))
                for method,t in ps.items():
                    assert isinstance(t,str)
                    vec = [1, len(ref), int(ref==t), Levenshtein.distance(ref,t)]
                    local[writer][method] += vec
                    lengths[method][outcome(ref,t)] += 1
                    if task == "msds":
                        by_kind[kind or "unspecified"][method] += vec
                if task in cases:
                    cases[task].append({"image":src,"writer":writer,"text":ref,"kind":kind,"geometry":geometry(src),**ps})
        for writer, vv in local.items():
            for m in ALL:
                met, code = (m3, m[3:]) if m.startswith("v3_") else (m4, m)
                assert list(map(int,vv[m])) == met["counts"][code][writer]
            add_in_place(groups[writer], vv)
            if refs is None:
                add_in_place(by_version[key.split("-",1)[0]], vv)
        if "fast_exits" in m4:
            assert set(m4["fast_exits"]) == set(METHODS)
            fast_audited += m4["images"]
            exits.update(m4["fast_exits"])
    if refs is None:
        assert len(groups) == 204 and skipped == 135
    assert fast_audited == COUNTS[task]
    result = clustered(groups,COUNTS[task],task,prev)
    result["output_lengths"] = {m:{t:lengths[m][t] for t in OUTCOME} for m in ALL}
    result["early_exits"] = dict(exits)
    result["fully_reconciled_images"] = result["models"]["greedy"]["images"]
    for method, counts in lengths.items():
        assert sum(counts.values())==COUNTS[task] and counts["exact"]==result["models"][method]["correct"]
    return result


def main():
    lock = verify()
    signatures = {"v4":sha(LOCK), "v3":sha(V3 / "protocol/evaluation_lock.json")}
    older = read(V3 / "test/summary.json")
    assert older["lock_sha256"] == signatures["v3"]
    jobs = {j[0]:j for j in gnt_jobs()}
    cases = {"names":[], "msds":[]}
    by_kind, by_version = defaultdict(vectors), defaultdict(vectors)
    res = {"winners":lock["winners"],"lock_sha256":signatures["v4"],"historical_lock_sha256":signatures["v3"],
           "methods":list(METHODS),"historical_methods":list(ALL[:4]),"historical_winner":"v3_"+older["winner"],
           "bootstrap":PLAN["bootstrap"],"tasks":{}}
    for t in COUNTS:
        res["tasks"][t] = ingest(t,cases,by_kind,by_version,signatures,older,jobs)
        print(t, COUNTS[t], res["tasks"][t]["clusters"], flush=True)
    for k,gr in (("msds_by_kind",by_kind),("full_gnt_versions",by_version)):
        res[k]={sub:{m:stats(v) for m,v in methods.items()} for sub,methods in gr.items()}
    res["full_gnt_empty_records"] = 135
    assert len(cases["msds"])==17 and len(cases["names"])==41
    store(EVAL/"signature_cases.json",cases)
    res["cases_sha256"]=sha(EVAL/"signature_cases.json")
    store(EVAL/"summary.json",res)


if __name__ == "__main__":
    main()
