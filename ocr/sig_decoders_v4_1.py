"""Mode-specific calibrated full-image, progressive and multi-source handwriting decoding."""

import ctypes as ct
from dataclasses import dataclass, field
from functools import lru_cache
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

from sig_preprocess_v4 import prepare_image_v4
from sig_v4_graphs import replay

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "artifacts/sig_v4_1"
FROZEN = ROOT / "artifacts/sig_v4"
DEFAULT_PRIORS = FROZEN / "priors_from_train.json"
SELECTION = RUN / "decode/selection.json"
M = 6
TEMPERATURE = 0.85
EARLY_GAP = 8.0
FRAME_TOP = 20
DEFAULT_PARAMS = {
    "alpha": 0.04,
    "gamma": 0.3,
    "eta": 0.8,
    "lambda": 0.2,
    "beta_cut": 0.35,
    "seg_weight": 0.65,
    "min_span": 17,
    "local_weight": 0.6,
    "consensus_weight": 0.4,
}
VIEW_WEIGHTS = np.array([0.34, 0.12, 0.16, 0.14, 0.12, 0.12], np.float64)
ALGORITHMS = ("greedy", "beam", "progressive", "best_of_8", "best_of_16")
VIEW_LABELS = (
    "standard",
    "scale_0.74",
    "scale_0.86",
    "scale_1.16",
    "shear_+7",
    "shear_-7",
)


def row_logz(logits):
    if logits.device.type == "cuda":
        from sig_v4_1_reductions import cuda_row_logz

        return cuda_row_logz(logits)
    return logits.float().logsumexp(-1)


def norm_topk(logits):
    if logits.device.type == "cuda":
        from sig_v4_1_reductions import cuda_norm_keys

        logz, keys = cuda_norm_keys(logits)
    else:
        logz = row_logz(logits)
        raw = logits.float().contiguous().view(torch.int32).long()
        ordered = torch.where(raw < 0, -2147483648 - raw, raw)
        scale = 1 << (logits.shape[-1] - 1).bit_length()
        keys = ordered * scale + (
            scale - 1 - torch.arange(logits.shape[-1], device=logits.device)
        )
    ids = keys.topk(FRAME_TOP, dim=-1).indices
    return logz, ids, logits.gather(-1, ids).float()


def _native():
    src = ROOT / "ctc_prefix_v3.cpp"
    folder = RUN / "runtime"
    folder.mkdir(parents=True, exist_ok=True)
    machine = f"{sys.platform}-{platform.machine()}".lower()
    dest = folder / (
        f"ctc_prefix_v41_{machine}_"
        + hashlib.sha256(src.read_bytes()).hexdigest()[:16]
        + ".so"
    )
    if not dest.exists():
        fd, tmp = tempfile.mkstemp(dir=folder)
        os.close(fd)
        try:
            omp = ["-fopenmp"] if sys.platform.startswith("linux") else []
            subprocess.run(
                [
                    "c++",
                    "-O3",
                    "-std=c++17",
                    "-fPIC",
                    "-shared",
                    *omp,
                    str(src),
                    "-o",
                    tmp,
                ],
                check=True,
                env={**os.environ, "TMPDIR": str(folder)},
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
    lib.decode_batch.argtypes = [
        P,
        I,
        I,
        I,
        I,
        I,
        P,
        P,
        P,
        P,
        P,
        P,
        F,
        F,
        F,
        P,
        P,
        P,
        P,
    ]
    lib.decode_batch.restype = None
    lib.exact_candidates.argtypes = [I, I, I, I, P, P, P, P, P]
    lib.exact_candidates.restype = None
    lib.candidate_priors.argtypes = [P, I, I, I, P, P, P, P]
    lib.candidate_priors.restype = None
    return lib


@lru_cache(maxsize=4)
def load_language_prior(path):
    prior = json.loads(Path(path).read_text())
    counts = prior.get("given_frequency", {})
    pool = set(prior["common_given"]) | set(counts)
    # A uniform component keeps every observed and unseen name character finite.
    smooth = {c: math.sqrt(counts.get(c, 0) + 0.5) for c in pool}
    mean = sum(smooth.values()) / max(len(smooth), 1) or 1.0
    base = float(prior["given_log_bonus"])

    def bonus(weight):
        return base + max(-2.0, min(3.0, math.log(0.25 + 0.75 * weight / mean)))

    prior["given_log_bonus_by_char"] = {
        c: bonus(weight) for c, weight in smooth.items()
    }
    prior["given_log_bonus_unseen"] = bonus(math.sqrt(0.5))
    return prior


class NativeCTC:
    def __init__(self, chars, path):
        self.lib = _native()
        priors = load_language_prior(str(path))
        table = {c: i for i, c in enumerate(chars) if i}
        keys, vals = [], []
        for a, transitions in priors["bigram"].items():
            if a not in table:
                continue
            for b, v in transitions.items():
                if b in table:
                    keys.append((table[a] << 32) | table[b])
                    vals.append(v)
        surname = set(priors["common_surnames"])
        arrays = [
            np.array(
                [priors["unigram"].get(c, priors["floor_logp"]) for c in chars],
                np.float32,
            ),
            np.array(
                [priors["unseen_transition_log_ratio"].get(c, 0) for c in chars],
                np.float32,
            ),
            np.array(
                [priors["surname_log_bonus"] if c in surname else 0 for c in chars],
                np.float32,
            ),
            np.array(
                [
                    priors["given_log_bonus_by_char"].get(
                        c, priors["given_log_bonus_unseen"]
                    )
                    for c in chars
                ],
                np.float32,
            ),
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
        order = np.asarray(order, dtype=np.intp)
        if not len(order):
            return []
        anchor = v.ink[(order // v.views) * v.views]
        narrow = anchor <= 52
        if not params["alpha"] and not params["gamma"]:
            return self._search(v, order, mode, params, k)
        results = [None] * len(order)
        for mask, setting in [
            (narrow, {**params, "alpha": 0.0, "gamma": 0.0}),
            (~narrow, params),
        ]:
            selected = np.flatnonzero(mask)
            if len(selected):
                ranked = self._search(v, order[selected], mode, setting, k)
                for j, rows in zip(selected, ranked):
                    results[j] = rows
        return results

    def _search(self, v, order, mode, params, k=10):
        ids, probs, blank, sizes, widths = [
            np.ascontiguousarray(a[order])
            for a in (v.ids, v.probs, v.blank, v.sizes, v.ink)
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
            [
                (tuple(map(int, s[:n])), float(r))
                for s, n, r in zip(row, ln, rk)
                if n >= 0
            ]
            for row, ln, rk in zip(seq, lens, ranks)
        ]


@dataclass
class Decoder:
    decoding_release = "v4_1"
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
                        raise ValueError(
                            "Training prior differs from the selected decoder"
                        )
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
    if arch.startswith("sig_v4_"):
        from sig_model_v4 import load_v4

        model, chars, device = load_v4(bundle, device)
    elif arch.startswith("sig_v3_"):
        from sig_model_v3 import load_v3

        model, chars, device = load_v3(bundle, device)
    elif arch.startswith("sig_v2_"):
        from sig_model_v2 import load_sig_checkpoint

        model, chars, device = load_sig_checkpoint(bundle, device)
    elif arch == "mixed":
        from infer import HandwritingRecognizer
        from transformers import (
            PPOCRV5MobileRecConfig,
            PPOCRV5MobileRecForTextRecognition,
        )

        model = HandwritingRecognizer(
            PPOCRV5MobileRecForTextRecognition(
                PPOCRV5MobileRecConfig.from_dict(bundle["config"])
            )
        )
        model.load_state_dict(bundle["state"])
        model.prepare_device(device)
        chars = bundle["characters"]
    else:
        raise ValueError(f"Unsupported OCR architecture {arch}")
    if selection is None:
        selection = SELECTION
    setting = (
        selection
        if isinstance(selection, dict)
        else json.loads(Path(selection).read_text())
    )
    modes = setting.get("modes")
    if modes is None:
        flat = setting.get("parameters", setting)
        modes = {mode: {"parameters": flat} for mode in ("general", "signature")}
    params = {}
    for mode in ("general", "signature"):
        values = {**DEFAULT_PARAMS, **modes[mode]["parameters"]}
        if not all(math.isfinite(values[k]) for k in DEFAULT_PARAMS):
            raise ValueError("All V4 decode parameters must be finite")
        params[mode] = values
        if mode == "general":
            segments = modes[mode].get("width_parameters", {})
            values["width_parameters"] = {}
            for key in ("single", "short", "line"):
                config = {
                    **{k: values[k] for k in DEFAULT_PARAMS},
                    **segments.get(key, {}),
                }
                if key == "single":
                    config.update(alpha=0.0, gamma=0.0, **{"lambda": 0.0})
                if not all(math.isfinite(config[k]) for k in DEFAULT_PARAMS):
                    raise ValueError("Width-specific parameters must be finite")
                values["width_parameters"][key] = config
    prior_file = Path(priors_path or DEFAULT_PRIORS)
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
    return max(round(w * 1.16), w + 6)


def _shape(w):
    span = _span(w)
    width = max(320, math.ceil(span / 64) * 64)
    steps = min(width // 8, math.ceil(span / 32) * 4 + 2)
    physical = (
        48 if width <= 512 else 24 if width <= 960 else 12 if width <= 1600 else 6
    )
    return width, steps, physical


def _views(array):
    source = Image.fromarray(array)
    w, h = source.size
    out = [array]
    for scale in (0.74, 0.86, 1.16):
        width = max(1, round(scale * w))
        out.append(np.asarray(source.resize((width, h), Image.Resampling.BILINEAR)))
    for angle in (7, -7):
        slope = math.tan(math.radians(angle))
        width = w + 6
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
def _physical_groups(p, arrays, views=6, batch_size=32, greedy_only=False):
    groups = {}
    for i, arr in enumerate(arrays):
        if (
            arr.ndim != 2
            or arr.shape[0] != 48
            or arr.dtype != np.uint8
            or arr.shape[1] < 1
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
                                pic.tobytes(), digest_size=8, person=b"sigv4rng"
                            ).digest(),
                            "little",
                        )
                    )
            lengths = [
                min(width // 8, math.ceil(pic.shape[1] / 8) + 2) for pic in pictures
            ]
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
                    np.array(
                        [] if greedy_only else [ink_width(pic) for pic in pictures],
                        np.int32,
                    ),
                    greedy,
                    seeds,
                    views,
                ),
            )


def _join(blocks):
    if len(blocks) == 1:
        return blocks[0]
    ids = [i for items, v in blocks for i in items]
    values = [v for _, v in blocks]

    def merge(k):
        rows = [getattr(v, k) for v in values]
        if rows[0] is None:
            return None
        if isinstance(rows[0], torch.Tensor):
            return torch.cat(rows)
        if isinstance(rows[0], np.ndarray):
            return np.concatenate(rows)
        return [x for block in rows for x in block]

    return ids, Visual(
        *(
            merge(k)
            for k in (
                "logits",
                "memory",
                "logz",
                "ids",
                "probs",
                "blank",
                "sizes",
                "ink",
                "greedy",
                "seeds",
            )
        ),
        views=values[0].views,
    )


def visual_groups(p, arrays, views=6, batch_size=32, greedy_only=False):
    """Join short logical batches only after the numerically canonical visual forward."""
    queued = []
    total = 0
    previous = None
    for ids, v in _physical_groups(p, arrays, views, batch_size, greedy_only):
        key = (v.logits.shape[1], v.memory.shape[1] if v.memory is not None else 0)
        limit = min(48, batch_size) if key[0] <= 32 and not greedy_only else len(ids)
        if queued and (key != previous or total + len(ids) > limit):
            yield _join(queued)
            queued = []
            total = 0
        queued.append((ids, v))
        total += len(ids)
        previous = key
        if total >= limit:
            yield _join(queued)
            queued = []
            total = 0
    if queued:
        yield _join(queued)


@torch.inference_mode()
def sampled_paths(v, indices):
    """Exact full-vocabulary temperature categorical draws, keyed to image bytes."""
    if not indices:
        return {}
    draws = 32
    steps = v.logits.shape[1]
    # CUDA's prefix-sum kernel selects a different scan layout depending on the number of
    # rows. Fix the entire shape for each frame bucket before computing the categorical CDF.
    # Padding duplicates the final sample and is discarded before CTC collapse.
    capacity = 4 if steps <= 32 else 1
    result = {}
    for offset in range(0, len(indices), capacity):
        chosen = indices[offset : offset + capacity]
        padded = [*chosen, *([chosen[-1]] * (capacity - len(chosen)))]
        rows = [i * M + j for i in padded for j in range(M)]
        selected = v.logits.index_select(0, torch.tensor(rows, device=v.logits.device))
        cdf = (selected / TEMPERATURE).softmax(-1).cumsum(-1).contiguous()
        cdf.clamp_(max=1.0)
        cdf[:, :, -1] = 1.0
        uniforms = [
            np.random.Generator(np.random.PCG64(v.seeds[i])).random(
                (M, steps, draws), dtype=np.float32
            )
            for i in chosen
        ]
        uniforms.extend([uniforms[-1]] * (capacity - len(chosen)))
        u = torch.as_tensor(np.concatenate(uniforms, axis=0), device=cdf.device)
        ids = torch.searchsorted(cdf, u, right=True).cpu().numpy()
        for j, i in enumerate(chosen):
            result[i] = [
                [
                    collapse(ids[j * M + m, : v.sizes[i * M + m], sample])
                    for sample in range(draws)
                ]
                for m in range(M)
            ]
    return result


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

            def teacher(mem, lengths, tokens, targets):
                with torch.autocast(
                    p.device.type, dtype=torch.bfloat16, enabled=p.device.type == "cuda"
                ):
                    logits = p.model.attention_logits(mem, lengths, tokens)
                logp = logits.gather(-1, targets.clamp_min(0)[:, :, None]).squeeze(
                    -1
                ).float() - row_logz(logits)
                mask = targets.ne(-100)
                return (
                    (logp.masked_fill(~mask, 0).sum(-1) / mask.sum(-1).clamp_min(1)),
                )

            (values,) = replay(
                p,
                "teacher",
                (mem, lengths, tokens, targets),
                teacher,
                mem.shape[1] == 40 and size <= 8,
            )
            means = values.cpu().tolist()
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
        slots = np.array(
            [i * v.views + j for i in indices for j in range(view_count)], np.int64
        )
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
        if view_count == 1:
            means = ctc[:, 0]
        else:
            actual_steps = lengths.reshape(len(indices), view_count).astype(np.float64)
            frame_factors = actual_steps[:, :1] / np.maximum(actual_steps, 1)
            adjusted = ctc.astype(np.float64) * frame_factors[:, :, None]
            means = np.logaddexp.reduce(
                adjusted + np.log(VIEW_WEIGHTS)[None, :, None], axis=1
            )
        for b, i in enumerate(indices):
            for j, h in enumerate(unions[i]):
                out[i][h] = (
                    float(ctc[b, 0, j]),
                    float(means[b, j]),
                    float(prior[b, j]),
                )
    return out


def _last_logits(p, memory, lengths, tokens, last):
    """The trained CausalScorer with its vocabulary projection applied only at the last real position."""
    import torch.nn.functional as F

    d = p.model.decoder
    tied = torch.cat((p.model.base.head.head.weight, d.special))
    embed = d.input_norm(d.token_up(F.embedding(tokens, tied)))
    embed = embed + d.positions[: tokens.shape[1]].to(embed.dtype)
    causal = torch.ones(
        (tokens.shape[1], tokens.shape[1]), dtype=torch.bool, device=p.device
    ).triu(1)
    mask = torch.arange(memory.shape[1], device=p.device)[None, :] >= lengths[:, None]
    hidden = d.layers(
        embed,
        memory,
        tgt_mask=causal,
        tgt_key_padding_mask=tokens.eq(0),
        memory_key_padding_mask=mask,
        tgt_is_causal=True,
    )
    final = hidden[torch.arange(len(last), device=p.device), last]
    return F.linear(d.to_vocab(final), tied, d.logit_bias)


@torch.inference_mode()
def prefix_conditionals(p, v, requests, top_k=0):
    """Exact next-character log probabilities given BOS and the full supplied prefix, without EOS teacher forcing."""
    if not requests:
        return []
    if getattr(p.model, "decoder", None) is None:
        raise ValueError("Autoregressive generation requires a trained causal decoder")
    cache = v.__dict__.setdefault("_next_cache", {})
    pending = {}
    for i, prefix, wanted in requests:
        key = (i, tuple(prefix))
        prior = cache.get(key)
        if (
            prior is None
            or len(prior["top"]) < top_k
            or any(t not in prior["scores"] for t in wanted)
        ):
            pending.setdefault(key, set()).update(wanted)
    groups = {}
    for (i, h), want in pending.items():
        size = 1 << max(0, len(h).bit_length())
        groups.setdefault(size, []).append((i, h, sorted(want)))
    for size, items in groups.items():
        physical = 32 if size <= 16 else 8
        for start in range(0, len(items), physical):
            part = items[start : start + physical]
            n = len(part)
            packed = np.zeros((physical, size), np.int64)
            packed[:, 0] = p.model.decoder.bos
            idx = np.full(physical, part[0][0] * v.views, np.int64)
            end = np.zeros(physical, np.int64)
            n_want = max(1, max(len(ws) for _, _, ws in part))
            targets = np.zeros(
                (physical, max(32, 1 << (n_want - 1).bit_length())), np.int64
            )
            for j, (i, h, want) in enumerate(part):
                packed[j, 1 : 1 + len(h)] = h
                idx[j] = i * v.views
                end[j] = len(h)
                targets[j, : len(want)] = want
            device = p.device
            memory = v.memory.index_select(0, torch.as_tensor(idx, device=device))
            lengths = torch.as_tensor(v.sizes[idx], device=device)

            def causal(mem, lengths, input_ids, last, wanted):
                with torch.autocast(
                    device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    logits = _last_logits(p, mem, lengths, input_ids, last)
                if top_k:
                    z, ids, values = norm_topk(logits)
                    tops = (ids[:, :10], (values - z[:, None])[:, :10])
                else:
                    z = row_logz(logits)
                    tops = ()
                return (logits.gather(1, wanted).float() - z[:, None], *tops)

            args = (
                memory,
                lengths,
                torch.from_numpy(packed).to(device),
                torch.from_numpy(end).to(device),
                torch.from_numpy(targets).to(device),
            )
            scored = replay(
                p,
                "next_top" if top_k else "next_tokens",
                args,
                causal,
                memory.shape[1] == 40 and size <= 8,
            )
            chosen = scored[0][:n].cpu().tolist()
            if top_k:
                keys = scored[1][:n].cpu().tolist()
                vals = scored[2][:n].cpu().tolist()
            for j, (i, h, want) in enumerate(part):
                rec = cache.setdefault((i, h), {"scores": {}, "top": []})
                rec["scores"].update(zip(want, chosen[j]))
                if top_k:
                    rec["top"] = [
                        (t, val)
                        for t, val in zip(keys[j], vals[j])
                        if 0 < t < len(p.chars)
                    ][: max(top_k, 6)]
                    rec["scores"].update(rec["top"])
    return [
        {
            "scores": {t: cache[i, tuple(h)]["scores"][t] for t in want},
            "top": cache[i, tuple(h)]["top"][:top_k],
        }
        for i, h, want in requests
    ]


def ar_proposals(p, v, indices):
    """Beam of three unconstrained next-character choices. Rank finalized sequences by their mean log P including EOS."""
    result = {i: [] for i in indices}
    if not indices or getattr(p.model, "decoder", None) is None:
        return result
    eos = p.model.decoder.eos
    limits = {
        i: min(8, max(2, int(v.ink[i * v.views]) // 23 + 2), int(v.sizes[i * v.views]))
        for i in indices
    }
    live = {i: [((), 0.0)] for i in indices}
    ended = {i: {} for i in indices}
    for depth in range(max(limits.values()) + 1):
        requests = [(i, y, [eos]) for i, rows in live.items() for y, s in rows]
        if not requests:
            break
        scores = iter(prefix_conditionals(p, v, requests, top_k=3))
        extend = {}
        for i, hyps in live.items():
            states = []
            for y, score in hyps:
                dist = next(scores)
                if y:
                    ended[i][y] = (score + dist["scores"][eos]) / (len(y) + 1)
                if depth < limits[i]:
                    states.extend(((*y, t), score + lp) for t, lp in dist["top"])
            states.sort(key=lambda kv: (-kv[1], kv[0]))
            best = sorted(ended[i].values(), reverse=True)
            if states and (len(best) < 2 or states[0][1] / (limits[i] + 1) > best[1]):
                extend[i] = states[:3]
        live = extend
    for i in indices:
        result[i] = sorted(ended[i], key=lambda y: (-ended[i][y], y))[:2]
    return result


def multiview_order(beams):
    # Round-robin by within-view rank to retain distinct high-probability readings from all six geometries.
    return list(
        dict.fromkeys(
            beam[r][0]
            for r in range(max(map(len, beams)))
            for beam in beams
            if len(beam) > r
        )
    )


def layered_pool(beams, samples, ar, progressive, cap):
    ordered = multiview_order(beams)
    origins = {}

    def put(y, source):
        if y not in origins and len(origins) >= cap:
            return
        tags = origins.setdefault(y, [])
        if source not in tags:
            tags.append(source)

    for y in ordered[:8]:
        put(y, "view_beam")
    if cap > 8:
        for source, extra in [
            ("autoregressive", ar[:2]),
            ("progressive", progressive[:2]),
        ]:
            for y in extra:
                put(y, source)
        for r in range(max(len(ordered), len(samples[0]) if samples else 0)):
            if samples and r < len(samples[0]):
                for rows in samples:
                    put(rows[r], "temperature")
            if r + 8 < len(ordered):
                put(ordered[r + 8], "view_beam")
            if len(origins) >= cap:
                break
    if cap > 8:
        # Check all source families even when a novel proposal arrived after the pool was full.
        coverage = {
            "view_beam": set(ordered),
            "autoregressive": set(ar[:2]),
            "progressive": set(progressive[:2]),
            "temperature": {h for stream in samples for h in stream},
        }
        origins = {
            h: [src for src, paths in coverage.items() if h in paths] for h in origins
        }
    return origins


def sub_visual(v, indices):
    if indices == list(range(len(v.greedy) // v.views)):
        return v
    rows = np.array(
        [i * v.views + m for i in indices for m in range(v.views)], np.int64
    )
    ids = torch.as_tensor(rows, device=v.logits.device)
    return Visual(
        v.logits.index_select(0, ids),
        v.memory.index_select(0, ids) if v.memory is not None else None,
        v.logz.index_select(0, ids),
        v.ids[rows],
        v.probs[rows],
        v.blank[rows],
        v.sizes[rows],
        v.ink[rows],
        [v.greedy[r] for r in rows],
        [v.seeds[i] for i in indices] if v.seeds else [],
        v.views,
    )


def prefix_beams(p, v, mode, params, mv):
    n = len(v.greedy) // v.views
    anchor = np.arange(n) * v.views
    base = p.native.search(v, anchor, mode, params, k=10)
    if not mv:
        return base, None
    more = p.native.search(
        v,
        [i * v.views + m for i in range(n) for m in range(1, v.views)],
        mode,
        params,
        k=10,
    )
    full = [
        [base[i], *more[i * (v.views - 1) : (i + 1) * (v.views - 1)]] for i in range(n)
    ]
    return base, full


def rank_rows(p, v, i, seqs, exact, attn, params, multi, local=None, sources=None):
    w = int(v.ink[i * v.views])
    alpha = params["alpha"] if w > 52 else 0.0
    gamma = params["gamma"] if w > 52 else 0.0
    ranked = []
    for h in seqs:
        one, combined, prior = exact[i][h]
        score = ((combined if multi else one) + alpha * prior) / (
            ((5 + len(h)) / 6) ** gamma
        )
        score -= params["eta"] * max(0, len(h) - max(1, w // 20))
        score += params["lambda"] * attn[i].get(h, 0.0)
        if sources is not None:
            # A missing local alignment or a single proposing family supplies zero extra support.
            score += params["local_weight"] * local.get(h, 0.0)
            score += params["consensus_weight"] * math.log(max(1, len(sources[h])))
        if math.isfinite(score):
            ranked.append((h, float(score)))
    return sorted(ranked, key=lambda t: (-t[1], t[0]))


def display(p, ranked, k, kind, early=False, trace=None, sources=None):
    result = {}
    for seq, score in ranked:
        text = "".join(p.chars[t] for t in seq)
        if text not in result:
            row = {"text": text, "score": float(score)}
            if sources:
                row["sources"] = sources[seq]
            result[text] = row
        if len(result) >= max(1, k):
            break
    if not result:
        raise RuntimeError("No finite V4 candidate")
    out = {
        "text": next(iter(result)),
        "candidates": list(result.values())[:k],
        "early_exit": early,
        "score_kind": kind,
    }
    if trace is not None:
        out["trace"] = trace
    return out


def evaluate_visual(p, v, arrays, mode, params, requests, k, cache=None):
    """Score all requested methods on the same physical visual group, without recomputing N=8 inside N=16."""
    cache = {} if cache is None else cache
    n = len(arrays)
    need_beam = any(m == "beam" for _, m, _ in requests)
    need_prog = any(m == "progressive" for _, m, _ in requests)
    sizes = [size for _, m, size in requests if m == "best_of_n"]
    mv = bool(sizes)
    cap = max(sizes, default=0)
    short = (
        [
            i
            for i in range(n)
            if v.ink[i * v.views] > 0
            and (v.ink[i * v.views] <= 280 or mode == "signature")
        ]
        if cap > 8
        else []
    )
    if "beams" not in cache:
        cache["beams"] = prefix_beams(p, v, mode, params, mv)
    beams, full = cache["beams"]
    prog = [None] * n
    if need_prog or cap > 8:
        from sig_progressive_v4_1 import progressive_search

        ids = list(range(n))
        selected = sub_visual(v, ids)
        found = progressive_search(
            p,
            selected,
            [arrays[i] for i in ids],
            [beams[i] for i in ids],
            mode,
            params,
            top_k=max(2, k),
        )
        for i, value in zip(ids, found):
            prog[i] = value
    if cap > 8 and "samples" not in cache:
        cache["samples"] = sampled_paths(v, list(range(n)))
        cache["ar"] = ar_proposals(p, v, short)
    pools = []
    unions = []
    for i in range(n):
        progressive = (
            [h for h, _ in prog[i]["ids_ranked"]] if prog[i] and i in short else []
        )
        pool = (
            layered_pool(
                full[i],
                cache.get("samples", {}).get(i, []),
                cache.get("ar", {}).get(i, []),
                progressive,
                cap,
            )
            if mv
            else {}
        )
        pools.append(pool)
        unions.append(
            list(dict.fromkeys([*(h for h, s in beams[i] if need_beam), *pool]))
        )
    exact = exact_scores(p, v, unions, mode, [mv] * n)
    attn = attn_scores(p, v, unions) if params["lambda"] else [{} for _ in range(n)]
    outputs = {key: [] for key, _, _ in requests}
    if cache.get("collect_n16_features"):
        cache["n16_features"] = []
    for i in range(n):
        for key, m, size in requests:
            if m == "greedy":
                row = {
                    "text": "".join(p.chars[t] for t in v.greedy[i * v.views]),
                    "candidates": [],
                    "early_exit": False,
                }
            elif m == "progressive":
                g = prog[i]
                row = display(
                    p, g["ids_ranked"], k, g["score_kind"], g["early_exit"], g["trace"]
                )
            else:
                seqs = (
                    [h for h, _ in beams[i]]
                    if m == "beam"
                    else (
                        multiview_order(full[i])[:size]
                        if size <= 8
                        else list(pools[i])[:size]
                    )
                )
                extended = m == "best_of_n" and size > 8
                evidence = (prog[i] or {}).get("local_alignment", {})
                source_set = pools[i] if extended else None
                ranked = rank_rows(
                    p,
                    v,
                    i,
                    seqs,
                    exact,
                    attn,
                    params,
                    m == "best_of_n",
                    evidence,
                    source_set,
                )
                if extended and cache.get("collect_n16_features"):
                    plain = rank_rows(p, v, i, seqs, exact, attn, params, True)
                    cache["n16_features"].append(
                        [
                            (
                                h,
                                score,
                                evidence.get(h, 0.0),
                                math.log(max(1, len(source_set[h]))),
                            )
                            for h, score in plain
                        ]
                    )
                src = (
                    ({h: ["view_beam"] for h in seqs} if size <= 8 else pools[i])
                    if m == "best_of_n"
                    else None
                )
                row = display(
                    p,
                    ranked,
                    k,
                    "exact_single" if m == "beam" else "frame_calibrated_weighted_ctc",
                    sources=src,
                )
                if m == "best_of_n" and k > 1:
                    row["pool_sources"] = {
                        source: [
                            "".join(p.chars[t] for t in h)
                            for h in seqs
                            if source in src[h]
                        ]
                        for source in (
                            "view_beam",
                            "temperature",
                            "autoregressive",
                            "progressive",
                        )
                    }
            outputs[key].append(row)
    return outputs


SUITE = (
    ("greedy", "greedy", 1),
    ("beam", "beam", 10),
    ("progressive", "progressive", 8),
    ("best_of_8", "best_of_n", 8),
    ("best_of_16", "best_of_n", 16),
)


def width_band(w):
    return "single" if w <= 52 else ("short" if w <= 200 else "line")


@torch.inference_mode()
def _run(p, arrays, mode, batch_size, requests, top_k):
    if mode not in ("general", "signature") or batch_size < 1 or not 0 <= top_k <= 5:
        raise ValueError("Invalid mode, batch size or top_k")
    for _, algo, n in requests:
        if (
            algo not in {"greedy", "beam", "progressive", "best_of_n"}
            or not 1 <= n <= 64
        ):
            raise ValueError("Invalid algorithm or candidate count")
    greedy = all(algo == "greedy" for _, algo, n in requests)
    views = (
        M if any(algo in {"best_of_n", "progressive"} for _, algo, n in requests) else 1
    )
    out = {key: [None] * len(arrays) for key, _, _ in requests}
    groups = {}
    for i, array in enumerate(arrays):
        key = width_band(ink_width(array)) if mode == "general" and not greedy else None
        groups.setdefault(key, []).append(i)
    for key, original in groups.items():
        params = (
            p.params[mode] if key is None else p.params[mode]["width_parameters"][key]
        )
        for sub_ids, v in visual_groups(
            p, [arrays[i] for i in original], views, batch_size, greedy
        ):
            ids = [original[i] for i in sub_ids]
            if greedy:
                for j, i in enumerate(ids):
                    out["greedy"][i] = {
                        "text": "".join(p.chars[t] for t in v.greedy[j]),
                        "candidates": [],
                        "early_exit": False,
                    }
            else:
                local = evaluate_visual(
                    p, v, [arrays[i] for i in ids], mode, params, requests, top_k
                )
                for method, rows in local.items():
                    for i, row in zip(ids, rows):
                        out[method][i] = row
    return out


def decode_prepared(
    p,
    arrays,
    decode="best_of_n",
    num_candidates=16,
    mode="general",
    batch_size=32,
    top_k=5,
):
    return _run(p, arrays, mode, batch_size, [(decode, decode, num_candidates)], top_k)[
        decode
    ]


def decode_batch(
    p,
    images,
    decode="best_of_n",
    num_candidates=16,
    mode="general",
    batch_size=32,
    top_k=5,
):
    return decode_prepared(
        p,
        [prepare_image_v4(img) for img in images],
        decode,
        num_candidates,
        mode,
        batch_size,
        top_k,
    )


def decode_suite_prepared(p, arrays, mode="general", batch_size=32, top_k=1):
    return _run(p, arrays, mode, batch_size, SUITE, top_k)
