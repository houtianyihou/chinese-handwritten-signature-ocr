"""Validation-only mathematical and singleton/batch regression checks for the five V4 methods."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sig_decoders_v4_1 import (
    DEFAULT_PARAMS,
    DEFAULT_PRIORS,
    RUN,
    SUITE,
    VIEW_WEIGHTS,
    Visual,
    collapse,
    decode_prepared,
    decode_suite_prepared,
    exact_scores,
    load_decoder,
    prefix_conditionals,
    visual_groups,
)
from sig_preprocess_v4 import prepare_image_v4
from tune_sig_v4_1_decode import DOMAINS


def checks(p, array):
    rng = np.random.default_rng(412)
    logits = torch.tensor(rng.normal(size=(6, 4, 3)), dtype=torch.float32)
    logz = logits.logsumexp(-1)
    lp = (logits - logz[:, :, None]).numpy()
    lens = np.array([4, 2, 3, 4, 3, 4], np.int32)
    ids = np.argsort(-lp, axis=2).astype(np.int32)
    v = Visual(
        logits,
        None,
        logz,
        ids,
        np.take_along_axis(lp, ids, axis=2),
        lp[:, :, 0].copy(),
        lens,
        np.full(6, 44, np.int32),
        [],
        [],
        6,
    )
    from types import SimpleNamespace

    ex = exact_scores(
        SimpleNamespace(native=p.native, device=torch.device("cpu")),
        v,
        [[(), (1,), (2,), (1, 2), (1, 1)]],
        "general",
        [True],
    )[0]
    accum = []
    for i, T in enumerate(lens):
        truth = {}
        for path in itertools.product(range(3), repeat=T):
            h = collapse(path)
            prob = np.exp(sum(float(lp[i, t, c]) for t, c in enumerate(path)))
            truth[h] = truth.get(h, 0.0) + prob
        accum.append(truth)
    err = max(
        abs(
            score[1]
            - np.log(
                sum(
                    w * tab.get(y, 0.0) ** (lens[0] / t)
                    for w, tab, t in zip(VIEW_WEIGHTS, accum, lens)
                )
            )
        )
        for y, score in ex.items()
    )
    assert err < 2e-5
    wide = {"alpha": 0.10, "gamma": 0.6, "eta": 0.8}
    assert p.native.search(v, [0], "signature", wide) == p.native.search(
        v, [0], "signature", {**wide, "alpha": 0.0, "gamma": 0.0}
    )
    _, real = next(visual_groups(p, [array], 1))
    ys = real.greedy[0] or (1,)
    wanted = [ys[-1], p.model.decoder.eos]
    queries = [(0, (), wanted), (0, ys[:1], wanted)]
    with torch.inference_mode():
        actual = prefix_conditionals(p, real, queries, top_k=3)
        gaps = []
        for (_, h, ws), got in zip(queries, actual):
            tok = torch.tensor([[p.model.decoder.bos, *h]], device=p.device)
            with torch.autocast(
                p.device.type, dtype=torch.bfloat16, enabled=p.device.type == "cuda"
            ):
                ref = p.model.attention_logits(
                    real.memory, torch.tensor(real.sizes, device=p.device), tok
                )[0, -1]
            raw = ref.float().log_softmax(-1).cpu()
            gaps += [abs(float(raw[w]) - got["scores"][w]) for w in ws]
    return {
        "calibrated_weighted_ctc_max_error": err,
        "narrow_alpha_gamma_explicitly_zero": True,
        "next_token_max_error_vs_unpadded_bf16_teacher": max(gaps),
    }


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--checkpoint", type=Path, required=True)
    a.add_argument("--selection", type=Path)
    a.add_argument("--per-domain", type=int, default=6)
    a.add_argument("--priors", type=Path, default=DEFAULT_PRIORS)
    a.add_argument("--output", type=Path, default=RUN / "decode/consistency.json")
    o = a.parse_args()
    torch.set_num_threads(1)
    p = load_decoder(o.checkpoint, "cuda", o.selection or DEFAULT_PARAMS, o.priors)
    mismatches = []
    checked = 0
    gap = 0.0
    counts = {}
    sources = {}
    overlaps = {
        "eligible_images": 0,
        "two_autoregressive": 0,
        "two_progressive": 0,
        "ar_outside_view_beams": 0,
        "progressive_outside_view_beams": 0,
    }
    for domain, (manifest, mode, _) in DOMAINS.items():
        rows = [json.loads(s) for s in (ROOT / manifest).read_text().splitlines()]
        rows.sort(key=lambda r: hashlib.sha256(r["image"].encode()).digest())
        arrays = []
        for row in rows[: o.per_domain]:
            with Image.open(ROOT / row["image"]) as img:
                arrays.append(prepare_image_v4(img))
        batch = decode_suite_prepared(p, arrays, mode=mode, top_k=5)
        for name, algo, n in SUITE:
            reverse = decode_prepared(p, arrays[::-1], algo, n, mode, top_k=5)[::-1]
            for i, (orig, rev) in enumerate(zip(batch[name], reverse)):
                single = decode_prepared(p, [arrays[i]], algo, n, mode, top_k=5)[0]
                if orig.get("pool_sources"):
                    memberships = orig["pool_sources"]
                    if name == "best_of_8":
                        assert not any(
                            memberships[k]
                            for k in ("temperature", "autoregressive", "progressive")
                        )
                    if name == "best_of_16" and memberships["autoregressive"]:
                        overlaps["eligible_images"] += 1
                        overlaps["two_autoregressive"] += (
                            len(memberships["autoregressive"]) == 2
                        )
                        overlaps["two_progressive"] += (
                            len(memberships["progressive"]) == 2
                        )
                        base = set(memberships["view_beam"])
                        overlaps["ar_outside_view_beams"] += len(
                            set(memberships["autoregressive"]) - base
                        )
                        overlaps["progressive_outside_view_beams"] += len(
                            set(memberships["progressive"]) - base
                        )
                    for kind, vals in orig["pool_sources"].items():
                        sources[kind] = sources.get(kind, 0) + len(vals)
                for form, other in [("singleton", single), ("reverse", rev)]:
                    aa = orig["candidates"]
                    bb = other["candidates"]
                    if (
                        orig["text"] != other["text"]
                        or [x["text"] for x in aa] != [x["text"] for x in bb]
                        or orig.get("trace") != other.get("trace")
                        or orig.get("pool_sources") != other.get("pool_sources")
                    ):
                        mismatches.append(
                            {
                                "domain": domain,
                                "i": i,
                                "algo": name,
                                "form": form,
                                "suite": orig,
                                "other": other,
                            }
                        )
                    gap = max(
                        [
                            gap,
                            *[
                                abs(x["score"] - y["score"])
                                for x, y in zip(aa, bb)
                                if x["text"] == y["text"]
                            ],
                        ]
                    )
                    checked += 1
        counts[domain] = len(arrays)
    formula = checks(p, arrays[0])
    from sig_decoders_v4_1 import rank_rows, width_band
    from sig_progressive_v4_1 import component, crop_graph
    from types import SimpleNamespace
    from math import log

    assert [width_band(w) for w in (52, 53, 200, 201)] == [
        "single",
        "short",
        "short",
        "line",
    ]
    assert all(component(ch) for ch in "阝氵扌亻艹辶钅讠礻纟宀疒犭忄饣衤")
    assert not any(component(ch) for ch in "水手人木姓名")
    assert all(
        b - a >= 17
        for a, ends in crop_graph(66, {12: 0.0, 17: 0.0, 42: 0.0}, 17).items()
        for b in ends
    )
    assert crop_graph(12, {}, 17) == {0: [12]}
    h = (1, 2)
    exact = [{h: (-9.0, -6.0, -2.0)}]
    attn = [{h: -0.8}]
    params = {
        **DEFAULT_PARAMS,
        "alpha": 0.04,
        "gamma": 0.6,
        "eta": 0.0,
        "lambda": 0.5,
        "local_weight": 0.6,
        "consensus_weight": 0.4,
    }
    toy = SimpleNamespace(views=6, ink=[100] * 6)
    calc = rank_rows(
        p,
        toy,
        0,
        [h],
        exact,
        attn,
        params,
        True,
        {h: 0.75},
        {h: ["view_beam", "temperature"]},
    )[0][1]
    expected = (-6.0 - 0.08) / (7 / 6) ** 0.6 - 0.4 + 0.6 * 0.75 + 0.4 * log(2.0)
    assert abs(calc - expected) < 1e-10
    if o.selection:
        conf = p.params["general"]["width_parameters"]
        assert conf["line"]["lambda"] > 0 and all(
            conf["single"][k] == 0 for k in ("alpha", "gamma", "lambda")
        )
    formula.update(
        multiview_gnmt_local_consensus_error=abs(calc - expected),
        pure_component_controls=True,
        min_internal_span_checked=True,
        width_edges_checked=True,
    )
    rep = {
        "n": sum(counts.values()),
        "counts": counts,
        "checked_comparisons": checked,
        "checkpoint_sha256": hashlib.sha256(o.checkpoint.read_bytes()).hexdigest(),
        "selection_sha256": hashlib.sha256(o.selection.read_bytes()).hexdigest()
        if o.selection
        else None,
        "suite_single_reversed_mismatches": mismatches,
        "max_matching_candidate_score_difference": gap,
        "formula_checks": formula,
        "pool_source_memberships": sources,
        "n16_source_overlap": overlaps,
    }
    rep["numerical_source_sha256"] = {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in (
            "sig_decoders_v4_1.py",
            "sig_v4_graphs.py",
            "sig_v4_1_reductions.py",
            "ctc_prefix_v3.cpp",
            "sig_progressive_v4_1.py",
            "sig_progressive_v4_ctc.py",
            "sig_progressive_v4_kernel.py",
        )
    }
    o.output.parent.mkdir(parents=True, exist_ok=True)
    o.output.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n")
    print(counts, len(mismatches), gap, formula, sources, flush=True)
    if (
        mismatches
        or gap > 1e-5
        or formula["next_token_max_error_vs_unpadded_bf16_teacher"] > 0.20
    ):
        raise RuntimeError("Review numerical comparison " + str(o.output))


if __name__ == "__main__":
    main()
