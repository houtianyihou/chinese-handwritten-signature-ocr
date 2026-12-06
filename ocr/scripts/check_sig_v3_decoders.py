"""Validate CTC recursion and per-image reproducibility using validation images only."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import time
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sig_decoders import (
    ALGORITHMS,
    DEFAULT_PARAMS,
    DEFAULT_PRIORS,
    RUN,
    _native,
    collapse,
    decode_prepared,
    decode_suite_prepared,
    load_decoder,
    prepare_image_v2,
    Visual,
    exact_scores,
    sampled_paths,
    build_pool,
    attn_scores,
    visual_groups,
)


def native_enumeration():
    # Repeated targets, a blank-only target and impossible paths.
    lp = np.log(
        np.array(
            [[0.31, 0.41, 0.28], [0.15, 0.64, 0.21], [0.34, 0.45, 0.21], [0.59, 0.21, 0.20]],
            np.float32,
        )
    )
    truth = {}
    for path in itertools.product(range(3), repeat=len(lp)):
        y = collapse(path)
        prob = np.exp(sum(lp[t, c] for t, c in enumerate(path)))
        truth[y] = truth.get(y, 0) + prob
    seqs = [*truth, (2, 2, 2)]
    tokens = np.zeros((1, len(seqs), len(lp)), np.int32)
    for j, h in enumerate(seqs):
        tokens[0, j, : len(h)] = h
    lens = np.array(list(map(len, seqs)), np.int32)
    sizes = np.array([len(lp)], np.int32)
    out = np.empty(len(seqs), np.float32)
    native = _native()
    native.exact_candidates(
        1, len(lp), 3, len(seqs), *(v.ctypes.data for v in (lp, sizes, tokens, lens, out))
    )
    assert np.isneginf(out[-1])
    err = max(abs(out[i] - np.log(truth[h])) for i, h in enumerate(seqs[:-1]))
    assert err < 2e-5
    return {
        "finite_transcripts": len(truth),
        "max_abs_log_error": float(err),
        "impossible_negative_infinity": True,
    }


def independent_math(p, example):
    # Use every frame label (no pruning) in a short exhaustive prefix oracle.
    rng = np.random.default_rng(2026)
    logits = rng.normal(size=(6, 3, 3)).astype(np.float32)
    tlog = torch.from_numpy(logits)
    logz = tlog.logsumexp(-1)
    lp = (tlog - logz[:, :, None]).numpy()
    top = np.argsort(-lp, axis=2).astype(np.int32)
    ordered = np.take_along_axis(lp, top, axis=2).astype(np.float32)
    sizes = np.full(6, 3, np.int32)
    widths = np.full(6, 20, np.int32)
    v = Visual(tlog, None, logz, top, ordered, lp[:, :, 0].copy(), sizes, widths, [], [1], 6)

    def all_scores(view):
        result = {}
        for path in itertools.product(range(3), repeat=3):
            h = collapse(path)
            result[h] = result.get(h, 0.0) + np.exp(
                sum(float(lp[view, t, c]) for t, c in enumerate(path))
            )
        return result

    tables = [all_scores(i) for i in range(6)]
    scores = p.native.search(v, [0], "general", {"alpha": 0.0, "gamma": 0.6, "eta": 0.8}, k=10)[0]
    truth = {
        h: np.log(prob) / (((5 + len(h)) / 6) ** 0.6) - 0.8 * max(0, len(h) - 1)
        for h, prob in tables[0].items()
    }
    expected = sorted(truth, key=lambda h: -truth[h])[:10]
    assert [h for h, _ in scores] == expected
    prefix_error = max(abs(truth[h] - sc) for h, sc in scores)
    assert prefix_error < 2e-5
    # exact_scores is device-local; the oracle deliberately runs on the CPU.
    host = SimpleNamespace(native=p.native, device=torch.device("cpu"))
    ex = exact_scores(host, v, [list(tables[0])], "general", [True])[0]
    mv_error = max(
        abs(x[1] - np.log(np.mean([table[h] for table in tables]))) for h, x in ex.items()
    )
    assert mv_error < 2e-5
    # Top-20 pruning in prefix search must never truncate temperature draws.
    u = Visual(
        torch.zeros(6, 2, 80),
        None,
        None,
        None,
        None,
        None,
        np.full(6, 2, np.int32),
        widths,
        [],
        [1234],
        6,
    )
    draws = sampled_paths(u, [0])[0]
    assert draws == sampled_paths(u, [0])[0]
    tokens = {t for view in draws for seq in view for t in seq}
    assert max(tokens) > 60
    row = [[(h, 0.0) for h in expected]] * 6
    small = build_pool([expected[0]] * 6, row, draws, 8)
    large = build_pool([expected[0]] * 6, row, draws, 16)
    assert small == large[:8] and len(set(large)) == len(large) == 16
    result = {
        "prefix_gnmt_width_max_abs_log_error": float(prefix_error),
        "multi_view_against_exhaustive_probability_mean": float(mv_error),
        "temperature_uniform_vocab_size": 80,
        "temperature_observed_distinct_tokens": len(tokens),
        "temperature_replay_identical": True,
        "nested_8_of_16_pool": True,
    }
    if getattr(p.model, "decoder", None) is not None:
        _, view = next(visual_groups(p, [example], 1))
        n0 = int(view.sizes[0])
        choices = p.native.search(view, [0], "signature", p.params)[0]
        hyps = [h for h, _ in choices]
        actual = attn_scores(p, view, [hyps])[0]
        with (
            torch.inference_mode(),
            torch.autocast(p.device.type, dtype=torch.bfloat16, enabled=p.device.type == "cuda"),
        ):
            raw = p.model.attention_scores(view.memory, n0, hyps).float().cpu().tolist()
        gap = max(abs(actual[h] - sc / (len(h) + 1)) for h, sc in zip(hyps, raw))
        # The oracle and production use different physical kernels under BF16.
        assert gap < 0.04
        result["attention_teacher_forcing_mean_with_eos_max_abs_error"] = gap
    return result


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--checkpoint", type=Path, required=True)
    a.add_argument("--priors", type=Path, default=DEFAULT_PRIORS)
    a.add_argument("--selection", type=Path)
    a.add_argument("--output", type=Path, default=RUN / "development/decoder_checks.json")
    a.add_argument("--per-domain", type=int, default=4)
    a.add_argument("--names", type=Path, default=Path("data/sig_v3/val_names.jsonl"))
    args = a.parse_args()
    p = load_decoder(args.checkpoint, "cuda", args.selection or DEFAULT_PARAMS, args.priors)
    torch.set_num_threads(1)
    domains = [
        "data/processed/val.jsonl",
        "data/hwdb1/processed/val.jsonl",
        "data/hwdb1/processed/val_single.jsonl",
        str(args.names),
    ]
    images = []
    for domain in domains:
        rows = [json.loads(s) for s in (ROOT / domain).read_text().splitlines()]
        ordered = sorted(rows, key=lambda r: hashlib.sha256(r["image"].encode()).digest())
        for r in ordered[: args.per_domain]:
            with Image.open(ROOT / r["image"]) as im:
                images.append(prepare_image_v2(im))
    begin = time.perf_counter()
    suite = decode_suite_prepared(p, images, top_k=5, mode="signature")
    elapsed = time.perf_counter() - begin
    failures = []
    largest_gap = 0.0
    for name, algo, n in [
        ("greedy", "greedy", 1),
        ("beam", "beam", 10),
        ("best_of_8", "best_of_n", 8),
        ("best_of_16", "best_of_n", 16),
    ]:
        bat = decode_prepared(p, images[::-1], algo, n, "signature", top_k=5)[::-1]
        for i, a in enumerate(suite[name]):
            single = decode_prepared(p, [images[i]], algo, n, "signature", top_k=5)[0]
            for other in (bat[i], single):
                if (
                    a["text"] != other["text"]
                    or a["early_exit"] != other["early_exit"]
                    or [c["text"] for c in a["candidates"]]
                    != [c["text"] for c in other["candidates"]]
                ):
                    failures.append({"row": i, "algorithm": name, "suite": a, "separate": other})
                for x, y in zip(a["candidates"], other["candidates"]):
                    if x["text"] == y["text"]:
                        largest_gap = max(largest_gap, abs(x["score"] - y["score"]))
    independent = independent_math(p, images[-1])
    rep = {
        "formula_checks": independent,
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "native_enumeration": native_enumeration(),
        "n": len(images),
        "algorithms": list(ALGORITHMS),
        "suite_seconds_cold": elapsed,
        "suite_single_reversed_mismatches": failures,
        "max_matching_candidate_score_difference": largest_gap,
        "max_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "candidate_counts": {
            key: [len(x["candidates"]) for x in val] for key, val in suite.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in rep.items() if k != "suite_single_reversed_mismatches"},
            ensure_ascii=False,
        ),
        len(failures),
        flush=True,
    )
    if failures or largest_gap > 1e-5:
        raise RuntimeError("Inconsistent decoding; see " + str(args.output))


if __name__ == "__main__":
    main()
