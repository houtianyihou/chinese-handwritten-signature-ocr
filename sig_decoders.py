"""Greedy, width-aware CTC beam and multi-view stochastic Best-of-N decoding."""

import ctypes as ct
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import threading

import numpy as np
from PIL import Image
import torch

from sig_preprocess import prepare_image_v2

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "artifacts/sig_v3"
DEFAULT_PRIORS = RUN / "priors_from_train.json"
SELECTION = RUN / "decode/selection.json"
M = 6
TEMPERATURE = 0.85
EARLY_GAP = 8.0
FRAME_TOP = 20
DEFAULT_PARAMS = {"alpha": 0.04, "gamma": 0.3, "eta": 0.7, "lambda": 0.2}
ALGORITHMS = ("greedy", "beam", "best_of_8", "best_of_16")
VIEW_LABELS = ("standard", "scale_0.74", "scale_0.86", "scale_1.16", "shear_+7", "shear_-7")


def row_logz(logits):
    if logits.device.type == "cuda":
        from sig_v3_reductions import cuda_row_logz

        return cuda_row_logz(logits)
    return logits.float().logsumexp(-1)


def norm_topk(logits):
    if logits.device.type == "cuda":
        from sig_v3_reductions import cuda_norm_keys

        logz, keys = cuda_norm_keys(logits)
    else:
        logz = row_logz(logits)
        raw = logits.float().contiguous().view(torch.int32).long()
        ordered = torch.where(raw < 0, -2147483648 - raw, raw)
        scale = 1 << (logits.shape[-1] - 1).bit_length()
        keys = ordered * scale + (scale - 1 - torch.arange(logits.shape[-1], device=logits.device))
    ids = keys.topk(FRAME_TOP, dim=-1).indices
    return logz, ids, logits.gather(-1, ids).float()


def _native():
    src = ROOT / "ctc_prefix_v3.cpp"
    folder = RUN / "runtime"
    folder.mkdir(parents=True, exist_ok=True)
    machine = f"{sys.platform}-{platform.machine()}".lower()
    dest = folder / (
        f"ctc_prefix_v3_{machine}_" + hashlib.sha256(src.read_bytes()).hexdigest()[:16] + ".so"
    )
    if not dest.exists():
        fd, tmp = tempfile.mkstemp(dir=folder)
        os.close(fd)
        try:
            omp = ["-fopenmp"] if sys.platform.startswith("linux") else []
            subprocess.run(
                ["c++", "-O3", "-std=c++17", "-fPIC", "-shared", *omp, str(src), "-o", tmp],
                check=True,
            )
            os.replace(tmp, dest)
        finally:
            Path(tmp).unlink(missing_ok=True)
    lib = ct.CDLL(str(dest))
    I, P, F = ct.c_int, ct.c_void_p, ct.c_float
    lib.make_priors.argtypes = [I, P, P, P, P, I, P, P]
    lib.make_priors.restype = P
    lib.free_priors.argtypes = [P]
    lib.free_priors.restype = None
    lib.decode_batch.argtypes = [P, I, I, I, I, I, P, P, P, P, P, P, F, F, F, P, P, P, P]
    lib.decode_batch.restype = None
    lib.exact_candidates.argtypes = [I, I, I, I, P, P, P, P, P]
    lib.exact_candidates.restype = None
    lib.candidate_priors.argtypes = [P, I, I, I, P, P, P, P]
    lib.candidate_priors.restype = None
    return lib


class NativeCTC:
    def __init__(self, chars, path):
        self.lib = _native()
        priors = json.loads(Path(path).read_text())
        table = {c: i for i, c in enumerate(chars) if i}
        keys, vals = [], []
        for a, transitions in priors["bigram"].items():
            if a not in table:
                continue
            for b, v in transitions.items():
                if b in table:
                    keys.append((table[a] << 32) | table[b])
                    vals.append(v)
        surname, given = set(priors["common_surnames"]), set(priors["common_given"])
        arrays = [
            np.array([priors["unigram"].get(c, priors["floor_logp"]) for c in chars], np.float32),
            np.array([priors["unseen_transition_log_ratio"].get(c, 0) for c in chars], np.float32),
            np.array(
                [priors["surname_log_bonus"] if c in surname else 0 for c in chars], np.float32
            ),
            np.array([priors["given_log_bonus"] if c in given else 0 for c in chars], np.float32),
        ]
        keys, vals = np.asarray(keys, np.uint64), np.asarray(vals, np.float32)
        self.handle = self.lib.make_priors(
            len(chars),
            *(x.ctypes.data for x in arrays),
            len(keys),
            keys.ctypes.data,
            vals.ctypes.data,
        )

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.free_priors(self.handle)

    def search(self, v, order, mode, params, k=10):
        ids, probs, blank, sizes, widths = [
            np.ascontiguousarray(a[order]) for a in (v.ids, v.probs, v.blank, v.sizes, v.ink)
        ]
        b, t, top = ids.shape
        seq = np.zeros((b, k, t), np.int32)
        lens = np.full((b, k), -1, np.int32)
        scores = np.full((b, k), -np.inf, np.float32)
        prior = np.zeros_like(scores)
        names = np.full(b, mode == "signature", np.int32)
        self.lib.decode_batch(
            self.handle,
            b,
            t,
            top,
            12,
            k,
            *(a.ctypes.data for a in (ids, probs, blank, sizes, names, widths)),
            params["alpha"],
            params["gamma"],
            params["eta"],
            *(a.ctypes.data for a in (seq, lens, scores, prior)),
        )
        ranks = (scores + params["alpha"] * prior) / np.power(
            (5 + np.maximum(lens, 0)) / 6, params["gamma"]
        ) - params["eta"] * np.maximum(0, lens - np.maximum(1, widths // 20)[:, None])
        return [
            [(tuple(map(int, s[:n])), float(r)) for s, n, r in zip(row, ln, rk) if n >= 0]
            for row, ln, rk in zip(seq, lens, ranks)
        ]


@dataclass
class Decoder:
    model: object
    chars: list
    device: torch.device
    stage: str
    params: dict
    prior_path: Path
    prior_hash: str
    _ctc: object = field(default=None, repr=False)
    _init_lock: object = field(default_factory=threading.Lock, repr=False)

    @property
    def native(self):
        if self._ctc is None:
            with self._init_lock:
                if self._ctc is None:
                    if (
                        self.prior_hash
                        and hashlib.sha256(self.prior_path.read_bytes()).hexdigest()
                        != self.prior_hash
                    ):
                        raise ValueError("Training prior differs from the selected decoder")
                    self._ctc = NativeCTC(self.chars, self.prior_path)
        return self._ctc


def load_decoder(checkpoint_or_bundle, device="auto", selection=None, priors_path=None):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    bundle = (
        checkpoint_or_bundle
        if isinstance(checkpoint_or_bundle, dict)
        else torch.load(checkpoint_or_bundle, map_location="cpu", weights_only=True)
    )
    arch = bundle.get("arch_version", "mixed")
    if arch.startswith("sig_v3_"):
        from sig_model_v3 import load_v3

        model, chars, device = load_v3(bundle, device)
    elif arch.startswith("sig_v2_"):
        from sig_model_v2 import load_sig_checkpoint

        model, chars, device = load_sig_checkpoint(bundle, device)
    elif arch == "mixed":
        from infer import HandwritingRecognizer
        from transformers import PPOCRV5MobileRecConfig, PPOCRV5MobileRecForTextRecognition

        model = HandwritingRecognizer(
            PPOCRV5MobileRecForTextRecognition(PPOCRV5MobileRecConfig.from_dict(bundle["config"]))
        )
        model.load_state_dict(bundle["state"])
        model.prepare_device(device)
        chars = bundle["characters"]
    else:
        raise ValueError(f"Unsupported OCR architecture {arch}")
    if selection is None:
        selection = SELECTION
    setting = selection if isinstance(selection, dict) else json.loads(Path(selection).read_text())
    params = setting.get("parameters", setting)
    prior_file = Path(priors_path or DEFAULT_PRIORS)
    if not all(k in params and math.isfinite(params[k]) for k in DEFAULT_PARAMS):
        raise ValueError("Decoder parameters must include finite alpha, gamma, eta and lambda")
    return Decoder(
        model,
        chars,
        device,
        arch.removeprefix("sig_"),
        dict(params),
        prior_file,
        setting.get("priors_sha256", ""),
    )


def _span(w):
    return min(3200, max(round(w * 1.16), w + 6))


def _shape(w):
    span = _span(w)
    width = max(320, math.ceil(span / 64) * 64)
    steps = min(width // 8, math.ceil(span / 32) * 4 + 2)
    physical = 48 if width <= 512 else 24 if width <= 960 else 12 if width <= 1600 else 6
    return width, steps, physical


def _views(array):
    source = Image.fromarray(array)
    w, h = source.size
    out = [array]
    for scale in (0.74, 0.86, 1.16):
        width = max(1, min(3200, round(scale * w)))
        out.append(np.asarray(source.resize((width, h), Image.Resampling.BILINEAR)))
    for angle in (7, -7):
        slope = math.tan(math.radians(angle))
        width = min(3200, w + 6)
        shift = (width - w) / 2
        matrix = (1, -slope, slope * (h - 1) / 2 - shift, 0, 1, 0)
        out.append(
            np.asarray(
                source.transform(
                    (width, h),
                    Image.Transform.AFFINE,
                    matrix,
                    resample=Image.Resampling.BILINEAR,
                    fillcolor=255,
                )
            )
        )
    return out


def ink_width(a):
    used = np.flatnonzero((a < 238).any(axis=0))
    return int(used[-1] - used[0] + 1) if len(used) else 0


def collapse(tokens):
    seq = []
    prev = -1
    for t in tokens:
        if t and t != prev:
            seq.append(int(t))
        prev = t
    return tuple(seq)


@dataclass
class Visual:
    logits: object
    memory: object
    logz: object
    ids: object
    probs: object
    blank: object
    sizes: np.ndarray
    ink: np.ndarray
    greedy: list
    seeds: list
    views: int


@torch.inference_mode()
def visual_groups(p, arrays, views=6, batch_size=32, greedy_only=False):
    groups = {}
    for i, arr in enumerate(arrays):
        if (
            arr.ndim != 2
            or arr.shape[0] != 48
            or arr.dtype != np.uint8
            or not 0 < arr.shape[1] <= 3200
        ):
            raise ValueError("Expected a preprocessed 48-by-W uint8 image")
        groups.setdefault(_shape(arr.shape[1]), []).append(i)
    for (width, steps, physical), group in groups.items():
        take = min(batch_size, physical // views)
        for start in range(0, len(group), take):
            selected = group[start : start + take]
            pictures = []
            seeds = []
            for i in selected:
                pic = arrays[i]
                pictures.extend(_views(pic) if views == M else [pic])
                if views == M:
                    seeds.append(
                        int.from_bytes(
                            hashlib.blake2b(
                                pic.tobytes(), digest_size=8, person=b"sigv3rng"
                            ).digest(),
                            "little",
                        )
                    )
            lengths = [min(width // 8, math.ceil(pic.shape[1] / 8) + 2) for pic in pictures]
            used = len(pictures)
            data = np.zeros((physical, 48, width), np.float32)
            for i, pic in enumerate(pictures):
                data[i, :, : pic.shape[1]] = pic.astype(np.float32) * (1 / 127.5) - 1
            pixels = (
                torch.from_numpy(data)
                .to(p.device)[:, None]
                .expand(-1, 3, -1, -1)
                .contiguous(memory_format=torch.channels_last)
            )
            sizes = torch.tensor(lengths + [1] * (physical - used), device=p.device)
            if p.stage == "mixed":
                encoded = p.model.adapt(p.model.features(pixels), sizes)
                logits = p.model.base.head.head(encoded[:, :steps].contiguous())
                memory = None
            else:
                with torch.autocast(
                    p.device.type, dtype=torch.bfloat16, enabled=p.device.type == "cuda"
                ):
                    encoded, memory = p.model.encode_pixels(pixels, sizes)
                    logits = p.model.ctc_head(encoded[:, :steps].contiguous())
                memory = memory[:used]
            logits = logits[:used]
            # torch.argmax selects the lowest id on exact BF16 ties; topk tie order differs.
            paths = logits.argmax(-1).cpu().numpy()
            greedy = [collapse(row[:n]) for row, n in zip(paths, lengths)]
            ids = probs = blank = logz = None
            if not greedy_only:
                logz, tokens, scores = norm_topk(logits)
                logits = logits.float()
                probs = (scores - logz[:, :, None]).cpu().numpy()
                ids = tokens.to(torch.int32).cpu().numpy()
                blank = (logits[:, :, 0] - logz).cpu().numpy()
            yield (
                selected,
                Visual(
                    logits,
                    memory,
                    logz,
                    ids,
                    probs,
                    blank,
                    np.asarray(lengths, np.int32),
                    np.array([] if greedy_only else [ink_width(pic) for pic in pictures], np.int32),
                    greedy,
                    seeds,
                    views,
                ),
            )


@torch.inference_mode()
def sampled_paths(v, indices):
    """Exact full-vocabulary temperature categorical draws, keyed to image bytes."""
    if not indices:
        return {}
    draws = 32
    steps = v.logits.shape[1]
    rows = np.array([[i * M + j for j in range(M)] for i in indices]).reshape(-1)
    selected = v.logits[torch.as_tensor(rows, device=v.logits.device)]
    cdf = (selected / TEMPERATURE).softmax(-1).cumsum(-1).contiguous()
    cdf.clamp_(max=1.0)
    cdf[:, :, -1] = 1.0
    uniforms = np.stack(
        [
            np.random.Generator(np.random.PCG64(v.seeds[i])).random(
                (M, steps, draws), dtype=np.float32
            )
            for i in indices
        ]
    ).reshape(len(rows), steps, draws)
    # An exact zero may otherwise select a leading, zero-mass class.
    u = torch.as_tensor(uniforms, device=cdf.device)
    ids = torch.searchsorted(cdf, u, right=True).cpu().numpy()
    result = {}
    for n, i in enumerate(indices):
        result[i] = [
            [collapse(ids[n * M + j, : v.sizes[i * M + j], s]) for s in range(draws)]
            for j in range(M)
        ]
    return result


def build_pool(greedy, beams, samples, n):
    # Alternate generation sources. The N=8 pool is exactly the first eight
    # elements of the N=16 pool for a given image and prefix configuration.
    ordered = dict.fromkeys([beams[0][0][0], *greedy, *[b[0][0] for b in beams if b]])
    for rank in range(max(32, max(map(len, beams)))):
        for j, beam in enumerate(beams):
            if rank + 1 < len(beam):
                ordered.setdefault(beam[rank + 1][0])
            if rank < len(samples[j]):
                ordered.setdefault(samples[j][rank])
        if len(ordered) >= n:
            break
    return list(ordered)[:n]


@torch.inference_mode()
def attn_scores(p, v, unions):
    """Causal log P including EOS, averaged by |y|+1, in fixed-shape batches."""
    out = [{} for _ in unions]
    if not getattr(p.model, "decoder", None):
        return out
    groups = {}
    for i, seqs in enumerate(unions):
        for seq in seqs:
            size = 1 << max(1, (len(seq)).bit_length())
            groups.setdefault(size, []).append((i, seq))
    for size, items in groups.items():
        phys = max(2, min(64, 256 // size))
        for start in range(0, len(items), phys):
            part = items[start : start + phys]
            fields = np.zeros((2, phys, size), np.int64)
            fields[0, :, 0] = p.model.decoder.bos
            fields[1].fill(-100)
            indices = np.full(phys, part[0][0] * v.views, np.int64)
            for j, (i, seq) in enumerate(part):
                n = len(seq)
                fields[0, j, 1 : n + 1] = seq
                fields[1, j, :n] = seq
                fields[1, j, n] = p.model.decoder.eos
                indices[j] = i * v.views
            ids = torch.as_tensor(indices, device=p.device)
            tokens, targets = torch.from_numpy(fields).to(p.device).unbind(0)
            mem = v.memory.index_select(0, ids)
            lengths = torch.as_tensor(v.sizes[indices], device=p.device)
            with torch.autocast(
                p.device.type, dtype=torch.bfloat16, enabled=p.device.type == "cuda"
            ):
                logits = p.model.attention_logits(mem, lengths, tokens).float()
            logp = logits.gather(-1, targets.clamp_min(0)[:, :, None]).squeeze(-1) - row_logz(
                logits
            )
            mask = targets.ne(-100)
            means = (logp.masked_fill(~mask, 0).sum(-1) / mask.sum(-1).clamp_min(1)).cpu().tolist()
            for (i, seq), score in zip(part, means):
                out[i][seq] = score
    return out


def exact_scores(p, v, unions, mode, multi_needed):
    """Exact native CTC forward over compact class columns, normalized over all classes."""
    out = [{} for _ in unions]
    if not any(unions):
        return out
    step = v.logits.shape[1]
    # Partition standard-only examples from multi-view rescoring examples; GNT
    # often needs the five other views only to confirm confident greedy agreement.
    for full in (False, True):
        indices = [i for i, s in enumerate(unions) if s and multi_needed[i] == full]
        if not indices:
            continue
        view_count = v.views if full else 1
        k = max(len(unions[i]) for i in indices)
        seq = np.zeros((len(indices), k, step), np.int32)
        lens = np.full((len(indices), k), -1, np.int32)
        for b, i in enumerate(indices):
            for j, h in enumerate(unions[i]):
                seq[b, j, : len(h)] = h
                lens[b, j] = len(h)
        names = np.full(len(indices), mode == "signature", np.int32)
        prior = np.zeros(lens.shape, np.float32)
        p.native.lib.candidate_priors(
            p.native.handle,
            len(indices),
            step,
            k,
            *(a.ctypes.data for a in (seq, lens, names, prior)),
        )
        tokens = np.unique(np.append(seq.flatten(), np.int32(0)))
        local = np.ascontiguousarray(
            np.searchsorted(tokens, seq).astype(np.int32).repeat(view_count, axis=0)
        )
        repeats = np.ascontiguousarray(lens.repeat(view_count, axis=0))
        slots = np.array([i * v.views + j for i in indices for j in range(view_count)], np.int64)
        rows = torch.as_tensor(slots, device=p.device)
        col = torch.as_tensor(tokens, device=p.device, dtype=torch.long)
        times = torch.arange(step, device=p.device)
        compact = (
            (
                v.logits[rows[:, None, None], times[None, :, None], col[None, None, :]]
                - v.logz[rows, :, None]
            )
            .contiguous()
            .cpu()
            .numpy()
        )
        lengths = np.ascontiguousarray(v.sizes[slots])
        ctc = np.empty(repeats.shape, np.float32)
        p.native.lib.exact_candidates(
            len(slots),
            step,
            len(tokens),
            k,
            *(a.ctypes.data for a in (compact, lengths, local, repeats, ctc)),
        )
        ctc = ctc.reshape(len(indices), view_count, k)
        means = np.logaddexp.reduce(ctc.astype(np.float64), axis=1) - math.log(view_count)
        for b, i in enumerate(indices):
            for j, h in enumerate(unions[i]):
                out[i][h] = (float(ctc[b, 0, j]), float(means[b, j]), float(prior[b, j]))
    return out


def features(p, v, mode, settings, cap, need_beam=True, need_mv=True, need_attn=True):
    """Build pools per prefix setting, sharing exact/attention scores for their union."""
    views = v.views
    n = len(v.greedy) // views
    standard = np.arange(0, n * views, views)
    beams_by_param = []
    any_uncertain = set()
    for params in settings:
        beams = p.native.search(v, standard, mode, params, k=10)
        early = [
            need_mv
            and len(beams[i]) >= 2
            and beams[i][0][1] - beams[i][1][1] >= EARLY_GAP
            and all(x == beams[i][0][0] for x in v.greedy[i * views : (i + 1) * views])
            for i in range(n)
        ]
        uncertain = [i for i in range(n) if need_mv and not early[i]]
        any_uncertain.update(uncertain)
        remaining = (
            p.native.search(
                v, [i * views + j for i in uncertain for j in range(1, views)], mode, params, k=10
            )
            if uncertain
            else []
        )
        mult = {
            i: [beams[i], *remaining[j * (views - 1) : (j + 1) * (views - 1)]]
            for j, i in enumerate(uncertain)
        }
        beams_by_param.append((beams, early, mult))
    samples = sampled_paths(v, sorted(any_uncertain))
    sets = [{} for _ in range(n)]
    details = []
    for beams, early, mult in beams_by_param:
        pools = []
        for i in range(n):
            if need_beam:
                sets[i].update(dict.fromkeys(y for y, _ in beams[i]))
            pool = (
                build_pool(v.greedy[i * views : (i + 1) * views], mult[i], samples[i], cap)
                if i in mult
                else []
            )
            sets[i].update(dict.fromkeys(pool))
            pools.append(pool)
        details.append((beams, early, pools))
    unions = [list(rows) for rows in sets]
    exact = exact_scores(p, v, unions, mode, [i in any_uncertain for i in range(n)])
    attention = attn_scores(p, v, unions) if need_attn else [{} for _ in unions]
    return details, exact, attention


def _pick(p, v, i, params, details, exact, attention, algorithm, n, top_k):
    beam, early, pools = details
    if algorithm == "best_of_n" and early[i]:
        # The shortcut is explicitly identified: these are standard-view prefix
        # scores, not rescored multi-view scores. No stochastic verification occurs.
        scored = beam[i][:n]
        shortcut = True
    else:
        seqs = [h for h, _ in beam[i]] if algorithm == "beam" else pools[i][:n]
        width_limit = max(1, int(v.ink[i * v.views]) // 20)
        scored = []
        for h in seqs:
            single, multi, prior = exact[i][h]
            cost = params["eta"] * max(0, len(h) - width_limit)
            if algorithm == "beam":
                acoustic = (single + params["alpha"] * prior) / (
                    ((5 + len(h)) / 6) ** params["gamma"]
                )
            else:
                acoustic = multi + params["alpha"] * prior
            sc = acoustic - cost + params["lambda"] * attention[i].get(h, 0.0)
            if math.isfinite(sc):
                scored.append((h, sc))
        scored.sort(key=lambda x: (-x[1], x[0]))
        shortcut = False

    def text(h):
        return "".join(p.chars[token] for token in h)

    # Multiple token IDs can map to one printable string in some legacy vocabularies.
    uniq = {}
    for h, s in scored:
        uniq.setdefault(text(h), float(s))
        if len(uniq) >= max(1, top_k):
            break
    return {
        "text": next(iter(uniq)),
        "candidates": [{"text": x, "score": s} for x, s in list(uniq.items())[:top_k]],
        "early_exit": shortcut,
        "score_kind": "standard_prefix"
        if shortcut
        else ("exact_single" if algorithm == "beam" else "exact_multiview"),
    }


@torch.inference_mode()
def _run(p, arrays, mode, batch_size, requests, top_k):
    if mode not in {"general", "signature"} or batch_size < 1 or not 0 <= top_k <= 5:
        raise ValueError("Invalid decoding mode, batch size or requested candidate count")
    for _, algo, n in requests:
        if algo not in {"greedy", "beam", "best_of_n"} or not 1 <= n <= 64:
            raise ValueError(
                "Decode must be greedy, beam or best_of_n with 1 through 64 candidates"
            )
    mv = any(algo == "best_of_n" for _, algo, n in requests)
    beam = any(algo == "beam" for _, algo, n in requests)
    result = {key: [None] * len(arrays) for key, _, _ in requests}
    for ids, v in visual_groups(
        p, arrays, M if mv else 1, batch_size, greedy_only=not (mv or beam)
    ):
        if mv or beam:
            details, exact, attention = features(
                p,
                v,
                mode,
                [p.params],
                max(n for _, _, n in requests),
                beam,
                mv,
                p.params["lambda"] != 0,
            )
        for key, algo, n in requests:
            for local, j in enumerate(ids):
                if algo == "greedy":
                    t = "".join(p.chars[t] for t in v.greedy[local * v.views])
                    row = {"text": t, "candidates": [], "early_exit": False}
                else:
                    row = _pick(p, v, local, p.params, details[0], exact, attention, algo, n, top_k)
                result[key][j] = row
    return result


def decode_prepared(
    p, arrays, decode="best_of_n", num_candidates=16, mode="general", batch_size=32, top_k=5
):
    return _run(p, arrays, mode, batch_size, [(decode, decode, num_candidates)], top_k)[decode]


def decode_batch(
    p, images, decode="best_of_n", num_candidates=16, mode="general", batch_size=32, top_k=5
):
    return decode_prepared(
        p, [prepare_image_v2(im) for im in images], decode, num_candidates, mode, batch_size, top_k
    )


def decode_suite_prepared(p, arrays, mode="general", batch_size=32, top_k=1):
    requests = [
        ("greedy", "greedy", 1),
        ("beam", "beam", 10),
        ("best_of_8", "best_of_n", 8),
        ("best_of_16", "best_of_n", 16),
    ]
    return _run(p, arrays, mode, batch_size, requests, top_k)
