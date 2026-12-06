"""Lock general and signature decoders independently using validation-only, two-phase grids."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

from PIL import Image
from rapidfuzz.distance import Levenshtein
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sig_decoders_v4 import (
    ALGORITHMS,
    DEFAULT_PARAMS,
    DEFAULT_PRIORS,
    M,
    RUN,
    SUITE,
    VIEW_WEIGHTS,
    attn_scores,
    evaluate_visual,
    exact_scores,
    load_decoder,
    multiview_order,
    prefix_beams,
    rank_rows,
    visual_groups,
)
from sig_preprocess_v4 import prepare_image_v4

DOMAINS = {
    "hwdb2": ("data/processed/val.jsonl", "general", 4114),
    "short": ("data/hwdb1/processed/val.jsonl", "general", 2700),
    "single": ("data/hwdb1/processed/val_single.jsonl", "general", 2700),
    "names": ("data/sig_v3/val_names.jsonl", "signature", 800),
}
CORE = [
    dict(alpha=a, gamma=g, eta=e)
    for a, g, e in itertools.product((0.0, 0.04), (0.0, 0.3, 0.6), (0.0, 0.8))
]
WEIGHTS = (0.0, 0.2, 0.5)
CUTS = [dict(beta_cut=b, seg_weight=s) for b, s in ((0.2, 0.35), (0.35, 0.65), (0.5, 1.0))]
RANK_SETTINGS = [{**h, "lambda": w} for h in CORE for w in WEIGHTS]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, data):
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


class Images(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        with Image.open(ROOT / row["image"]) as im:
            return row["text"], prepare_image_v4(im)


def collate(batch):
    return batch


def loader(domain, limit):
    manifest, mode, n = DOMAINS[domain]
    rows = [json.loads(x) for x in (ROOT / manifest).read_text().splitlines()]
    if len(rows) != n or any(x.get("split", "val") != "val" for x in rows):
        raise ValueError("Wrong validation manifest " + manifest)
    if limit:
        rows = sorted(rows, key=lambda r: hashlib.sha256(r["image"].encode()).digest())[:limit]
    rows.sort(key=lambda r: r.get("width", 128) / r.get("height", 48))
    return DataLoader(Images(rows), batch_size=96, num_workers=3, collate_fn=collate)


def add(record, target, guess):
    record[0] += 1
    record[1] += len(target)
    record[2] += Levenshtein.distance(target, guess)
    record[3] += int(target == guess)


def metrics(raw):
    n, c, e, x = raw
    return {"n": n, "characters": c, "edits": e, "exact": x, "cer": e / c, "accuracy": x / n}


def loss(mode, table):
    if mode == "signature":
        return 1 - table["names"]["accuracy"]
    return (table["hwdb2"]["cer"] + table["short"]["cer"] + 1 - table["single"]["accuracy"]) / 3


def core_group(p, v, mode, truths, counters):
    n = len(truths)
    beams = []
    pools = []
    unions = [{} for _ in range(n)]
    for param in CORE:
        beam, full = prefix_beams(p, v, mode, param, True)
        pool = [multiview_order(g)[:8] for g in full]
        for i in range(n):
            unions[i].update(dict.fromkeys([*pool[i], *(seq for seq, _ in beam[i])]))
        beams.append(beam)
        pools.append(pool)
    unions = [list(s) for s in unions]
    exact = exact_scores(p, v, unions, mode, [True] * n)
    attention = attn_scores(p, v, unions)
    for j, param in enumerate(RANK_SETTINGS):
        q = j // len(WEIGHTS)
        for i, tr in enumerate(truths):
            for meth, seqs in [
                ("beam", [seq for seq, _ in beams[q][i]]),
                ("best_of_8", pools[q][i]),
            ]:
                y = rank_rows(p, v, i, seqs, exact, attention, param, meth == "best_of_8")[0][0]
                add(counters[j][meth], tr, "".join(p.chars[t] for t in y))


def run_domain(p, folder, phase, domain, protocol_sha, opts, param=None):
    out = folder / f"{phase}_{domain}.json"
    if out.exists():
        old = json.loads(out.read_text())
        if old["protocol_sha256"] != protocol_sha or old["core"] != param:
            raise RuntimeError("Stale domain cache")
        return old
    mode = DOMAINS[domain][1]
    methods = ("beam", "best_of_8") if phase == "ranking" else ALGORITHMS
    settings = RANK_SETTINGS if phase == "ranking" else CUTS
    counters = [{m: [0, 0, 0, 0] for m in methods} for item in settings]
    begin = time.perf_counter()
    seen = 0
    for batch in loader(domain, opts.smoke_limit):
        truths, arrays = zip(*batch)
        for indices, v in visual_groups(p, arrays, M):
            target = [truths[j] for j in indices]
            if phase == "ranking":
                core_group(p, v, mode, target, counters)
            else:
                cache = {}
                ims = [arrays[j] for j in indices]
                for j, cut in enumerate(CUTS):
                    result = evaluate_visual(p, v, ims, mode, {**param, **cut}, SUITE, 1, cache)
                    for m in ALGORITHMS:
                        for tr, row in zip(target, result[m], strict=True):
                            add(counters[j][m], tr, row["text"])
        seen += len(batch)
        if seen % 480 < len(batch) or seen == min(
            opts.smoke_limit or DOMAINS[domain][2], DOMAINS[domain][2]
        ):
            print(phase, domain, seen, round(time.perf_counter() - begin, 1), "s", flush=True)
    result = {
        "protocol_sha256": protocol_sha,
        "core": param,
        "rows": seen,
        "seconds": time.perf_counter() - begin,
        "grid": [{m: metrics(counts) for m, counts in setting.items()} for setting in counters],
    }
    atomic(out, result)
    return result


def by_mode(mode, records, settings, methods):
    results = []
    for j, h in enumerate(settings):
        tables = {
            m: {dom: d["grid"][j][m] for dom, d in records.items() if DOMAINS[dom][1] == mode}
            for m in methods
        }
        vals = {m: loss(mode, t) for m, t in tables.items()}
        results.append(
            {
                "parameters": h,
                "objectives": vals,
                "val_metrics": tables,
                "objective": sum(vals.values()) / len(vals),
            }
        )
    return results


def tune(args):
    torch.set_num_threads(1)
    ckpt = args.checkpoint.resolve()
    model_hash = digest(ckpt)
    prior_hash = digest(args.priors)
    if not args.smoke_limit:
        expected = RUN / "stage4_hybrid_attn/model.pt"
        if ckpt != expected.resolve():
            raise ValueError("Only the validation-selected V4 hybrid can be calibrated")
        stage = json.loads(expected.with_name("selection.json").read_text())
        if stage["completed_epochs"] != 8 or not 4 <= stage["selected_epoch"] <= 8:
            raise ValueError("An eligible joint-training epoch has not been selected")
        if stage["selected_validation"]["names"]["attention_teacher_nll_per_token"] >= 1.0:
            raise ValueError("Open-name teacher-forced NLL is above the release gate")
        if stage["checkpoint_sha256"] != model_hash:
            raise ValueError("Selected hybrid digest disagrees")
    folder = RUN / "decode/by_model" / model_hash
    sources = {
        f: digest(ROOT / f)
        for f in (
            "sig_decoders_v4.py",
            "sig_v4_reductions.py",
            "sig_v4_graphs.py",
            "ctc_prefix_v3.cpp",
            "sig_preprocess_v4.py",
            "sig_progressive_v4.py",
            "sig_progressive_v4_ctc.py",
            "sig_progressive_v4_kernel.py",
            "scripts/tune_sig_v4_decode.py",
        )
    }
    if args.smoke_limit:
        fingerprint = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()[:10]
        folder = (
            RUN / "development/grid_smoke" / f"{model_hash[:16]}-{args.smoke_limit}-{fingerprint}"
        )
    folder.mkdir(parents=True, exist_ok=True)
    prot = {
        "checkpoint_sha256": model_hash,
        "priors_sha256": prior_hash,
        "source_sha256": sources,
        "figure_split": "validation only",
        "manifests": {
            k: {"path": f, "sha256": digest(ROOT / f), "mode": m, "n": n}
            for k, (f, m, n) in DOMAINS.items()
        },
        "ranking_grid": RANK_SETTINGS,
        "progressive_grid": CUTS,
        "algorithm_order": list(ALGORITHMS),
        "mode_objectives": {
            "general": "mean of HWDB2 validation CER, random short-string CER and isolated character error",
            "signature": "open-name exact error",
        },
        "phase_selection": "First minimize mean of beam and Best-of-8 mode errors. Fix these settings and minimize progressive error over three joint cut/segment settings. Compare all five algorithms with the chosen settings.",
        "tiebreak": "lower sum |parameter| then grid order, final method ties follow algorithm_order",
        "beam": 12,
        "standard_k": 10,
        "ar_live_width": 3,
        "ar_complete": 2,
        "ar_stop": "EOS scoring, maximum min(8, max(2, ink_width//23+2), standard_frames), exact optimistic stopping bound",
        "multiview_calibration": "sum in probability space of weighted exp(exact CTC * T0/Tm)",
        "view_weights": VIEW_WEIGHTS.tolist(),
        "n8_sources": "round-robin six frame-pruned CTC prefix beams by rank",
        "n16_sources": "up to 8 MV sequences then top-2 AR and top-2 progressive for short images followed by stochastic CTC paths and further MV beam candidates",
        "narrow_width_max": 52,
        "narrow_rule": "zero alpha and gamma in prefix generation and verifier; width oversplitting cost retained",
        "temperature": 0.85,
        "general_max_ar_progressive_ink_width": 280,
        "signature_ar_progressive": "all nonempty widths; above 280 use progressive frame spans",
        "smoke_limit": args.smoke_limit,
    }
    protocol_path = folder / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != prot:
        raise RuntimeError("Existing registration differs")
    if not protocol_path.exists():
        atomic(protocol_path, prot)
    ph = digest(protocol_path)
    selected = folder / "selection.json"
    if not selected.exists():
        p = load_decoder(ckpt, "cuda", DEFAULT_PARAMS, args.priors)
        rank = {d: run_domain(p, folder, "ranking", d, ph, args) for d in DOMAINS}
        best = {}
        phase1 = {}
        for mode in ("general", "signature"):
            phase1[mode] = by_mode(mode, rank, RANK_SETTINGS, ("beam", "best_of_8"))
            best[mode] = min(
                phase1[mode],
                key=lambda x: (x["objective"], sum(abs(v) for v in x["parameters"].values())),
            )["parameters"]
        atomic(folder / "ranking_grid.json", phase1)
        g = {
            d: run_domain(p, folder, "progressive", d, ph, args, best[DOMAINS[d][1]])
            for d in DOMAINS
        }
        modes = {}
        all_prog = {}
        for mode in ("general", "signature"):
            table = by_mode(mode, g, CUTS, ALGORITHMS)
            all_prog[mode] = table
            chosen = min(
                table,
                key=lambda x: (
                    x["objectives"]["progressive"],
                    sum(abs(v) for v in x["parameters"].values()),
                ),
            )
            winner = min(ALGORITHMS, key=chosen["objectives"].get)
            modes[mode] = {
                **chosen,
                "official": not bool(args.smoke_limit),
                "parameters": {**best[mode], **chosen["parameters"]},
                "winner_algorithm": winner,
                "winner_decode": "best_of_n" if winner.startswith("best_of") else winner,
                "winner_num_candidates": 8 if winner == "best_of_8" else 16,
            }
        atomic(folder / "progressive_grid.json", all_prog)
        atomic(
            selected,
            {
                "official": not bool(args.smoke_limit),
                "checkpoint_sha256": model_hash,
                "priors_sha256": prior_hash,
                "protocol_sha256": ph,
                "modes": modes,
                "elapsed_domain_seconds": {
                    d: {"ranking": rank[d]["seconds"], "progressive": g[d]["seconds"]}
                    for d in DOMAINS
                },
            },
        )
    if not args.smoke_limit:
        if digest(ckpt) != model_hash or digest(args.priors) != prior_hash:
            raise RuntimeError("The checkpoint or train-only prior changed during calibration")
        for name, expected_hash in sources.items():
            if digest(ROOT / name) != expected_hash:
                raise RuntimeError(f"Source changed during validation: {name}")
        for record in prot["manifests"].values():
            if digest(ROOT / record["path"]) != record["sha256"]:
                raise RuntimeError("Validation manifest changed during calibration")
        public = RUN / "decode/selection.json"
        if public.exists() and public.read_bytes() != selected.read_bytes():
            raise RuntimeError("Conflicting decoder release")
        if not public.exists():
            temp = public.with_suffix(".part")
            temp.write_bytes(selected.read_bytes())
            temp.replace(public)
    info = json.loads(selected.read_text())
    print(
        "Selected",
        selected,
        {
            m: (x["parameters"], x["winner_algorithm"], x["objectives"])
            for m, x in info["modes"].items()
        },
        flush=True,
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--checkpoint", required=True, type=Path)
    a.add_argument("--priors", type=Path, default=DEFAULT_PRIORS)
    a.add_argument("--smoke-limit", type=int, default=0)
    tune(a.parse_args())
