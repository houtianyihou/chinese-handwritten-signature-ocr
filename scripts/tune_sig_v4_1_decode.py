"""Select V4.1 width routing, segmentation and candidate fusion on four development sets."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sig_decoders_v4_1 import (
    ALGORITHMS,
    DEFAULT_PARAMS,
    DEFAULT_PRIORS,
    FROZEN,
    M,
    RUN,
    SUITE,
    VIEW_WEIGHTS,
    attn_scores,
    decode_suite_prepared,
    evaluate_visual,
    exact_scores,
    ink_width,
    load_decoder,
    multiview_order,
    prefix_beams,
    rank_rows,
    visual_groups,
    width_band,
)

# The V4 validation manifest reader applies its frozen preprocessing and split checks.
# Its only writable methods are never called by this release.
from tune_sig_v4_decode import DOMAINS, add, atomic, digest, loader, loss, metrics

MODEL = FROZEN / "stage4_hybrid_attn/model.pt"
FROZEN_MODEL = "e687253858156bff6ab7d259a5d3f68895c5cbf30af8ee12f337ea65b30d7f6f"
FROZEN_PRIOR = "8818a010c6df644a03333361ee3cafed9d79909dd58a75d3f2efe64c6ff138fb"
SEG_WIDTH = (16, 17, 18)
LOCAL = (0.25, 0.60, 1.00)
CONSENSUS = (0.15, 0.40, 0.80)
CORE = tuple(
    dict(alpha=a, gamma=g, eta=0.0)
    for a, g in itertools.product((0.0, 0.04), (0.0, 0.3, 0.6))
)
RANK = {
    domain: [
        {**base, "lambda": lam}
        for base in CORE
        for lam in ((0.2, 0.5, 0.8) if domain == "hwdb2" else (0.0, 0.2, 0.5))
    ]
    for domain in ("hwdb2", "short", "names")
}
SOURCES = (
    "sig_decoders_v4_1.py",
    "sig_progressive_v4_1.py",
    "sig_v4_1_reductions.py",
    "scripts/check_sig_v4_1_decoders.py",
    "scripts/tune_sig_v4_1_decode.py",
    "scripts/tune_sig_v4_decode.py",
    "sig_v4_graphs.py",
    "sig_preprocess_v4.py",
    "ctc_prefix_v3.cpp",
    "sig_progressive_v4_ctc.py",
    "sig_progressive_v4_kernel.py",
    "sig_model_v4.py",
)
FORMULA = {
    "width": "standard-view ink width after frozen preprocessing; <=52 single, 53..200 short, >200 line",
    "terminal": "(logsumexp_m(log(w_m)+T0/Tm*log P_CTC(y|m)) + alpha*LM)/((5+len(y))/6)^gamma - eta*overlength + lambda*mean log P_attn(y,EOS)",
    "progressive": "terminal + seg_weight*(width-weighted crop log P_CTC + beta_cut*cut quality log score) - 24*pure_component_count (signature or ink width >52). 6 views in standalone and suite",
    "n16": "terminal + local_weight*exp(best_covering_local(candidate)-best_covering_local(overall)) + consensus_weight*log(number of distinct proposing families). Missing coverage, confident whole-span shortcut and single-family consensus each contribute zero for the corresponding feature",
    "local": "covering local = sum(span_width/ink_width * crop singleton log probability) + beta_cut * sum(log boundary plausibility) - 24*pure_component_count; for >280 frame spans substitute frame probabilities",
    "families": ["view_beam", "autoregressive", "progressive", "temperature"],
    "view_weights": VIEW_WEIGHTS.tolist(),
    "search_order": "fit mean beam/N8 error in each width's designated validation domain; tune shared min width on Progressive name accuracy; fit shared positive N16 weights on name accuracy; replay all four validation domains with five deployed algorithms",
    "tie": "minimize error, then parameter magnitude, then grid order. Final algorithm ties follow greedy, beam, progressive, N8, N16.",
}


def validated_cache(path, protocol, produce):
    if path.exists():
        record = json.loads(path.read_text())
        if record.get("protocol_sha256") != protocol:
            raise RuntimeError(f"Stale validation cache: {path}")
        return record["data"]
    data = produce()
    atomic(path, {"protocol_sha256": protocol, "data": data})
    return data


def progress(label, domain, seen, total, start):
    if seen % 480 < 96 or seen == total:
        print(
            label,
            domain,
            seen,
            "/",
            total,
            round(time.monotonic() - start, 1),
            "s",
            flush=True,
        )


def required_width(domain, w):
    return (
        domain == "names"
        or width_band(w) == {"short": "short", "hwdb2": "line"}[domain]
    )


def tune_core(p, domain, limit):
    mode = DOMAINS[domain][1]
    settings = RANK[domain]
    counts = [{key: [0, 0, 0, 0] for key in ("beam", "best_of_8")} for _ in settings]
    seen = 0
    start = time.monotonic()
    for batch in loader(domain, limit):
        filtered = [
            (ref, im) for ref, im in batch if required_width(domain, ink_width(im))
        ]
        if filtered:
            refs, images = zip(*filtered)
            for idx, v in visual_groups(p, images, M):
                n = len(idx)
                subsets = []
                unions = [{} for _ in idx]
                for base in CORE:
                    beams, full = prefix_beams(p, v, mode, base, True)
                    candidates = [
                        ([h for h, _ in beam], multiview_order(group)[:8])
                        for beam, group in zip(beams, full, strict=True)
                    ]
                    subsets.append(candidates)
                    for i, (one, eight) in enumerate(candidates):
                        unions[i].update(dict.fromkeys([*one, *eight]))
                union = [list(row) for row in unions]
                exact = exact_scores(p, v, union, mode, [True] * n)
                attention = attn_scores(p, v, union)
                for j, param in enumerate(settings):
                    for i, (one, eight) in enumerate(subsets[j // 3]):
                        for method, pool, multi in [
                            ("beam", one, False),
                            ("best_of_8", eight, True),
                        ]:
                            best = rank_rows(
                                p, v, i, pool, exact, attention, param, multi
                            )[0][0]
                            add(
                                counts[j][method],
                                refs[idx[i]],
                                "".join(p.chars[t] for t in best),
                            )
        seen += len(batch)
        progress("rank", domain, seen, limit or DOMAINS[domain][2], start)
    table = []
    for setting, count in zip(settings, counts, strict=True):
        result = {k: metrics(v) for k, v in count.items()}
        error = (
            sum(
                (1 - v["accuracy"] if domain == "names" else v["cer"])
                for v in result.values()
            )
            / 2
        )
        table.append({"parameters": setting, "objective": error, "metrics": result})
    j = min(
        range(len(table)),
        key=lambda i: (table[i]["objective"], sum(map(abs, settings[i].values())), i),
    )
    return {
        "selected": settings[j],
        "eligible_n": counts[j]["beam"][0],
        "scores": table,
    }


def tune_segmentation(p, core, limit):
    grid = list(itertools.product(LOCAL, CONSENSUS))
    counts = {
        w: {"progressive": [0, 0, 0, 0], "n16": [[0, 0, 0, 0] for _ in grid]}
        for w in SEG_WIDTH
    }
    start = time.monotonic()
    seen = 0
    for batch in loader("names", limit):
        refs, images = zip(*batch)
        for idx, v in visual_groups(p, images, M):
            ims = [images[j] for j in idx]
            cache = {"collect_n16_features": True}
            for w in SEG_WIDTH:
                params = {
                    **DEFAULT_PARAMS,
                    **core,
                    "beta_cut": 0.5,
                    "seg_weight": 1.0,
                    "min_span": w,
                }
                rows = evaluate_visual(
                    p,
                    v,
                    ims,
                    "signature",
                    params,
                    (
                        ("progressive", "progressive", 8),
                        ("best_of_16", "best_of_n", 16),
                    ),
                    1,
                    cache,
                )
                for i, j in enumerate(idx):
                    add(
                        counts[w]["progressive"],
                        refs[j],
                        rows["progressive"][i]["text"],
                    )
                    for pos, (local, consensus) in enumerate(grid):
                        h = min(
                            cache["n16_features"][i],
                            key=lambda c: (
                                -(c[1] + local * c[2] + consensus * c[3]),
                                c[0],
                            ),
                        )[0]
                        add(
                            counts[w]["n16"][pos],
                            refs[j],
                            "".join(p.chars[t] for t in h),
                        )
        seen += len(batch)
        progress("width/local/consensus", "names", seen, limit or 800, start)
    width = min(SEG_WIDTH, key=lambda w: (-counts[w]["progressive"][3], w))
    k = min(
        range(len(grid)), key=lambda j: (-counts[width]["n16"][j][3], sum(grid[j]), j)
    )
    return {
        "selected": {
            "min_span": width,
            "local_weight": grid[k][0],
            "consensus_weight": grid[k][1],
        },
        "scores": [
            {
                "min_span": w,
                "progressive": metrics(counts[w]["progressive"]),
                "n16": [
                    {"local_weight": a, "consensus_weight": b, **metrics(m)}
                    for (a, b), m in zip(grid, counts[w]["n16"], strict=True)
                ],
            }
            for w in SEG_WIDTH
        ],
    }


def replay_domain(p, domain, limit):
    mode = DOMAINS[domain][1]
    counts = {m: [0, 0, 0, 0] for m in ALGORITHMS}
    bands = {key: 0 for key in ("single", "short", "line")}
    start = time.monotonic()
    seen = 0
    for batch in loader(domain, limit):
        refs, images = zip(*batch)
        for image in images:
            bands[width_band(ink_width(image))] += 1
        rows = decode_suite_prepared(p, images, mode, top_k=1)
        for method, predictions in rows.items():
            for ref, row in zip(refs, predictions, strict=True):
                add(counts[method], ref, row["text"])
        seen += len(batch)
        progress("frozen replay", domain, seen, limit or DOMAINS[domain][2], start)
    return {
        "width_counts": bands,
        "n": seen,
        "methods": {k: metrics(v) for k, v in counts.items()},
        "seconds": time.monotonic() - start,
    }


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, default=MODEL)
    cli.add_argument("--priors", type=Path, default=DEFAULT_PRIORS)
    cli.add_argument("--smoke-limit", type=int, default=0)
    o = cli.parse_args()
    torch.set_num_threads(1)
    cp, pr = digest(o.checkpoint), digest(o.priors)
    if (cp, pr) != (FROZEN_MODEL, FROZEN_PRIOR):
        raise ValueError(
            "V4.1 requires the selected V4 hybrid and its original train-only priors"
        )
    files = {name: digest(ROOT / name) for name in SOURCES}
    protocol = {
        "version": "4.1",
        "checkpoint_sha256": cp,
        "priors_sha256": pr,
        "source_sha256": files,
        "manifests": {
            d: {"path": m, "sha256": digest(ROOT / m), "mode": mode, "n": n}
            for d, (m, mode, n) in DOMAINS.items()
        },
        "ranking_grid": RANK,
        "min_width_candidates": SEG_WIDTH,
        "local_weights": LOCAL,
        "consensus_weights": CONSENSUS,
        "smoke_limit": o.smoke_limit,
        "formula": FORMULA,
    }
    fingerprint = hashlib.sha256(
        json.dumps(protocol, sort_keys=True).encode()
    ).hexdigest()[:16]
    folder = (
        RUN / ("development" if o.smoke_limit else "decode") / "grids" / fingerprint
    )
    folder.mkdir(parents=True, exist_ok=True)
    meta = folder / "protocol.json"
    if not meta.exists():
        atomic(meta, protocol)
    ph = digest(meta)
    public = RUN / "decode/selection.json"
    if not o.smoke_limit and public.exists():
        if json.loads(public.read_text())["protocol_sha256"] != ph:
            raise RuntimeError("Existing V4.1 release disagrees with registration")
        print("Reused", public, flush=True)
        return

    def cached(label, fn):
        return validated_cache(folder / (label + ".json"), ph, fn)

    p = load_decoder(o.checkpoint, "cuda", DEFAULT_PARAMS, o.priors)
    core = {
        d: cached("rank_" + d, lambda d=d: tune_core(p, d, o.smoke_limit))["selected"]
        for d in RANK
    }
    extra = cached(
        "geometry_fusion_names",
        lambda: tune_segmentation(p, core["names"], o.smoke_limit),
    )["selected"]
    flat = {**DEFAULT_PARAMS, **extra, "beta_cut": 0.35, "seg_weight": 0.65}
    segments = {
        "single": {
            **flat,
            "alpha": 0.0,
            "gamma": 0.0,
            "lambda": 0.0,
            "eta": 0.0,
            "local_weight": 0.0,
            "consensus_weight": 0.0,
        },
        "short": {**flat, **core["short"]},
        "line": {**flat, **core["hwdb2"]},
    }
    modes = {
        "general": {"parameters": segments["short"], "width_parameters": segments},
        "signature": {
            "parameters": {**flat, **core["names"], "beta_cut": 0.5, "seg_weight": 1.0}
        },
    }
    del p
    p = load_decoder(
        o.checkpoint, "cuda", {"modes": modes, "priors_sha256": pr}, o.priors
    )
    replays = {
        d: cached("frozen_" + d, lambda d=d: replay_domain(p, d, o.smoke_limit))
        for d in DOMAINS
    }
    for mode, entry in modes.items():
        table = {
            algo: {
                d: x["methods"][algo]
                for d, x in replays.items()
                if DOMAINS[d][1] == mode
            }
            for algo in ALGORITHMS
        }
        objective = {algo: loss(mode, table[algo]) for algo in ALGORITHMS}
        winner = min(ALGORITHMS, key=objective.get)
        entry.update(
            official=not bool(o.smoke_limit),
            objectives=objective,
            val_metrics=table,
            winner_algorithm=winner,
            winner_decode="best_of_n" if winner.startswith("best_of") else winner,
            winner_num_candidates=8 if winner == "best_of_8" else 16,
        )
    final = {
        "official": not bool(o.smoke_limit),
        "checkpoint_sha256": cp,
        "priors_sha256": pr,
        "protocol_sha256": ph,
        "protocol_path": str(meta.relative_to(ROOT)),
        "source_sha256": files,
        "formula": FORMULA,
        "modes": modes,
        "manifest_width_counts": {d: r["width_counts"] for d, r in replays.items()},
    }
    if (
        cp != digest(o.checkpoint)
        or pr != digest(o.priors)
        or files != {k: digest(ROOT / k) for k in files}
    ):
        raise RuntimeError("Inputs changed during selection")
    if any(
        v["sha256"] != digest(ROOT / v["path"]) for v in protocol["manifests"].values()
    ):
        raise RuntimeError("Validation manifest changed during selection")
    atomic(folder / "selection.json", final)
    if not o.smoke_limit:
        atomic(public, final)
    print(
        "Selected",
        [(k, v["winner_algorithm"], v["objectives"]) for k, v in modes.items()],
        flush=True,
    )


if __name__ == "__main__":
    main()
