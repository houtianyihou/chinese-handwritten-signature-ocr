"""Select shared V3 decoding parameters on the four full validation sets."""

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
from sig_decoders import (
    ALGORITHMS,
    DEFAULT_PARAMS,
    DEFAULT_PRIORS,
    EARLY_GAP,
    FRAME_TOP,
    M,
    RUN,
    TEMPERATURE,
    VIEW_LABELS,
    _pick,
    features,
    load_decoder,
    prepare_image_v2,
    visual_groups,
)

DOMAINS = {
    "hwdb2": ("data/processed/val.jsonl", "general", 4114),
    "short": ("data/hwdb1/processed/val.jsonl", "general", 2700),
    "single": ("data/hwdb1/processed/val_single.jsonl", "general", 2700),
    "names": ("data/sig_v3/val_names.jsonl", "signature", 800),
}
PREFIX = [
    dict(alpha=a, gamma=g, eta=e)
    for a, g, e in itertools.product((0.0, 0.04), (0.0, 0.3, 0.6), (0.0, 0.8))
]
LAMBDAS = (0.0, 0.2, 0.5)
RENDER = (("beam", "beam", 10), ("best_of_8", "best_of_n", 8), ("best_of_16", "best_of_n", 16))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path, data):
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def add(stats, key, truth, pred):
    row = stats.setdefault(key, [0, 0, 0, 0])
    row[0] += 1
    row[1] += len(truth)
    row[2] += Levenshtein.distance(truth, pred)
    row[3] += int(truth == pred)


def metrics(counter):
    return {
        k: {"n": n, "characters": c, "edits": e, "exact": x, "cer": e / c, "accuracy": x / n}
        for k, (n, c, e, x) in counter.items()
    }


def objective(counter):
    return (
        counter["hwdb2"]["cer"]
        + counter["short"]["cer"]
        + (1 - counter["single"]["accuracy"])
        + (1 - counter["names"]["accuracy"])
    ) / 4


class Images(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        with Image.open(ROOT / self.rows[i]["image"]) as im:
            return self.rows[i]["text"], prepare_image_v2(im)


def collate(batch):
    return batch


def register(folder, ckpt_sha, domains, args):
    params = [
        {"parameters": {**r, "lambda": w}, "index": k * len(LAMBDAS) + j}
        for k, r in enumerate(PREFIX)
        for j, w in enumerate(LAMBDAS)
    ]
    protocol = {
        "checkpoint_sha256": ckpt_sha,
        "priors_sha256": digest(args.priors),
        "manifests": {},
        "prefix_grid": PREFIX,
        "lambda_grid": list(LAMBDAS),
        "settings": params,
        "four_domain_objective": "(hwdb2_CER + short_CER + 1-single_accuracy + 1-names_accuracy)/4",
        "parameter_objective": "mean of beam, best_of_8 and best_of_16 four-domain errors using one shared parameter vector",
        "parameter_tie_break": "lower sum of |alpha|, |gamma|, |eta| and |lambda|, then grid index",
        "algorithm_tie_break": list(ALGORITHMS),
        "model_mode_by_domain": {k: v[1] for k, v in domains.items()},
        "beam_width": 12,
        "standard_rescore_topk": 10,
        "frame_topk": FRAME_TOP,
        "frame_log_prune": 14.0,
        "views": VIEW_LABELS,
        "temperature": TEMPERATURE,
        "random_draws_per_view": 32,
        "pool_order": "standard beam top1; six view greedy; six beam top1; alternate beam rank and temperature draw across views, preserving first occurrence",
        "image_seed": "BLAKE2b-64 of prepared pixels, personalization sigv3rng, little endian; NumPy PCG64",
        "early_gap": EARLY_GAP,
        "early_condition": "all six greedies equal the first standard prefix and standard rank gap >= threshold",
        "beam_score": "(exact standard-view CTC + alpha*train_log_prior)/GNMT - eta*excess + lambda*attn_mean",
        "best_of_n_score": "logmeanexp of six exact CTCs + alpha*train_log_prior - eta*excess + lambda*attn_mean",
        "ink_excess": "max(0, token_count - max(1, floor(standard_ink_width_pixels/20)))",
        "source_sha256": {
            f: digest(ROOT / f)
            for f in (
                "sig_decoders.py",
                "ctc_prefix_v3.cpp",
                "sig_v3_reductions.py",
                "scripts/tune_sig_v3_decode.py",
            )
        },
        "smoke_limit": args.smoke_limit,
    }
    for k, (path, mode, count) in domains.items():
        protocol["manifests"][k] = {
            "path": path,
            "sha256": digest(ROOT / path),
            "expected_count": count,
        }
    path = folder / "protocol.json"
    normalized = json.loads(json.dumps(protocol))
    if path.exists():
        if json.loads(path.read_text()) != normalized:
            raise RuntimeError("Existing protocol differs at " + str(path))
    else:
        atomic(path, protocol)
    return protocol


def tune(args):
    torch.set_num_threads(1)
    checkpoint = args.checkpoint.resolve()
    ckpt_sha = digest(checkpoint)
    if not args.smoke_limit:
        expected = RUN / "stage4_hybrid_attn/model.pt"
        marker = expected.with_name("selection.json")
        if checkpoint != expected.resolve() or not marker.is_file():
            raise ValueError("Complete the seven-round V3 hybrid model selection before tuning")
        if json.loads(marker.read_text())["checkpoint_sha256"] != ckpt_sha:
            raise RuntimeError("Checkpoint differs from the selected hybrid EMA")
    folder = RUN / "decode/by_model" / ckpt_sha
    if args.smoke_limit:
        folder = (
            RUN
            / "development/grid_smoke"
            / (ckpt_sha + "_" + str(args.smoke_limit) + "_" + digest(Path(__file__))[:10])
        )
    folder.mkdir(parents=True, exist_ok=True)
    domains = dict(DOMAINS)
    if args.smoke_names:
        if not args.smoke_limit:
            raise ValueError("A custom validation fixture is only allowed for a smoke run")
        domains["names"] = (
            args.smoke_names,
            "signature",
            len((ROOT / args.smoke_names).read_text().splitlines()),
        )
    prot = register(folder, ckpt_sha, domains, args)
    path = folder / "selection.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["protocol_sha256"] != digest(folder / "protocol.json"):
            raise RuntimeError("Released selection protocol mismatch")
        print("Using existing selection", path, flush=True)
        return path
    p = load_decoder(args.checkpoint, "cuda", DEFAULT_PARAMS, args.priors)
    settings = [s["parameters"] for s in prot["settings"]]
    accum = [{a: {} for a, _, _ in RENDER} for _ in settings]
    greedy = {}
    timings = {}
    for domain, (manifest, mode, expected) in domains.items():
        path_domain = folder / (domain + ".json")
        if path_domain.exists():
            saved = json.loads(path_domain.read_text())
            if saved["protocol_sha256"] != digest(folder / "protocol.json"):
                raise RuntimeError("Incompatible domain cache")
            greedy[domain] = saved["greedy"]
            for k, setting in enumerate(accum):
                for algo, _, _ in RENDER:
                    setting[algo][domain] = saved["counts"][k][algo]
            timings[domain] = saved["seconds"]
            continue
        begin = time.perf_counter()
        rows = [json.loads(s) for s in (ROOT / manifest).read_text().splitlines()]
        if len(rows) != expected or any(r.get("split", "val") != "val" for r in rows):
            raise ValueError(f"Invalid validation manifest {manifest}")
        if args.smoke_limit:
            rows = sorted(rows, key=lambda r: hashlib.sha256(r["image"].encode()).digest())[
                : args.smoke_limit
            ]
        rows.sort(key=lambda r: r.get("width", 128) / r.get("height", 48))
        batches = DataLoader(Images(rows), batch_size=96, num_workers=3, collate_fn=collate)
        seen = 0
        for batch in batches:
            truths, arrays = zip(*batch)
            for indices, v in visual_groups(p, arrays, M):
                detail, exact, attention = features(p, v, mode, PREFIX, 16, True, True, True)
                for i, j in enumerate(indices):
                    g = "".join(p.chars[t] for t in v.greedy[i * M])
                    add(greedy, domain, truths[j], g)
                for k, params in enumerate(settings):
                    d = k // len(LAMBDAS)
                    for algo, call, n in RENDER:
                        for i, j in enumerate(indices):
                            pred = _pick(p, v, i, params, detail[d], exact, attention, call, n, 0)[
                                "text"
                            ]
                            add(accum[k][algo], domain, truths[j], pred)
            seen += len(batch)
            if seen % 480 < len(batch) or seen == len(rows):
                print(
                    domain,
                    seen,
                    "/",
                    len(rows),
                    "elapsed",
                    round(time.perf_counter() - begin, 1),
                    flush=True,
                )
        timings[domain] = time.perf_counter() - begin
        atomic(
            path_domain,
            {
                "protocol_sha256": digest(folder / "protocol.json"),
                "greedy": greedy[domain],
                "counts": [{a: r[a][domain] for a, _, _ in RENDER} for r in accum],
                "seconds": timings[domain],
            },
        )
    results = []
    gmetric = metrics(greedy)
    for params, counts in zip(settings, accum):
        tables = {
            "greedy": gmetric,
            **{algorithm: metrics(domain_counts) for algorithm, domain_counts in counts.items()},
        }
        objectives = {algorithm: objective(stats) for algorithm, stats in tables.items()}
        mean = sum(objectives[a] for a, _, _ in RENDER) / 3
        results.append(
            {
                "parameters": params,
                "objective": mean,
                "objectives": objectives,
                "val_metrics": tables,
            }
        )
    best = min(
        results, key=lambda row: (row["objective"], sum(abs(x) for x in row["parameters"].values()))
    )
    winner = min(ALGORITHMS, key=lambda a: best["objectives"][a])
    selection = {
        **best,
        "checkpoint_sha256": ckpt_sha,
        "priors_sha256": prot["priors_sha256"],
        "winner_decode": "best_of_n" if winner.startswith("best_of") else winner,
        "winner_num_candidates": 8 if winner == "best_of_8" else 16,
        "winner_algorithm": winner,
        "protocol_sha256": digest(folder / "protocol.json"),
        "validation_domain_seconds": timings,
        "official": not bool(args.smoke_limit),
    }
    atomic(folder / "grid.json", results)
    atomic(path, selection)
    print("Selected", path, best["parameters"], winner, best["objectives"], flush=True)
    return path


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--checkpoint", required=True, type=Path)
    arg.add_argument("--priors", type=Path, default=DEFAULT_PRIORS)
    arg.add_argument("--smoke-limit", type=int, default=0)
    arg.add_argument("--smoke-names")
    args = arg.parse_args()
    chosen = tune(args)
    if not args.smoke_limit:
        public = RUN / "decode/selection.json"
        if public.exists() and public.read_bytes() != chosen.read_bytes():
            raise RuntimeError("Existing finalized decoder conflicts with validation result")
        if not public.exists():
            temp = public.with_suffix(".part")
            temp.write_bytes(chosen.read_bytes())
            temp.replace(public)
        print("Final V3 decode lock:", public, digest(public), flush=True)


if __name__ == "__main__":
    main()
