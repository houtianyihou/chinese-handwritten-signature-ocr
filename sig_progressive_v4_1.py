"""Left-to-right handwriting recognition with independent crop evidence and full-image context."""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
import torch

from sig_progressive_v4_ctc import singleton_scores as _singleton_scores


def singleton_scores(logits, logz, sizes):
    if logits.is_cuda:
        from sig_v4_1_reductions import cache_scope

        with cache_scope():
            return _singleton_scores(logits, logz, sizes)
    return _singleton_scores(logits, logz, sizes)


K = 6
BEAM = 8
MAX_SHORT = 280
# Positional forms with no independent lexical reading in ordinary modern Chinese names.
# Ordinary standalone characters (e.g. 水, 手, 人, 玉) remain eligible.
COMPONENTS = frozenset(
    "阝氵扌亻艹辶钅讠礻纟宀疒犭忄饣衤冫亠勹匚卩夂廴彐彡攵灬爫牜罒耂虍覀訁釒飠糹龰丬乚乛⺅⺾⻏⻖"
)
COMPONENT_PENALTY = 24.0


def component(char):
    return char in COMPONENTS or len(char) == 1 and 0x2E80 <= ord(char) <= 0x2FD5


def boundaries(array, blank_logp, labels):
    active = np.flatnonzero((array < 238).any(axis=0))
    if not len(active):
        return 0, 0, {}
    left, right = int(active[0]), int(active[-1] + 1)
    w = right - left
    ink = (255.0 - array[:, left:right].astype(np.float32)).mean(0) / 255
    density = gaussian_filter1d(ink, 2.0, mode="nearest")
    valley = 1.0 - density / max(float(density.max()), 1e-6)
    # The CNN output stride is eight source columns. Padded tail frames lie outside the ink.
    centers = (np.arange(len(labels)) + 0.5) * 8 - left
    blank = np.exp(np.minimum(blank_logp, 0))
    blank_at = np.interp(np.arange(w), centers, blank)
    quality = 0.60 * valley + 0.40 * blank_at
    proposed = set(find_peaks(-density, plateau_size=1)[0].tolist())
    peaks = find_peaks(blank, plateau_size=1)[0]
    proposed.update(int(round(centers[t])) for t in peaks)
    for t in np.flatnonzero(labels[1:] != labels[:-1]) + 1:
        proposed.add(int(t * 8 - left))
    chosen = []
    for x in sorted(
        (x for x in proposed if 8 <= x <= w - 8), key=lambda x: (-quality[x], x)
    ):
        if all(abs(x - y) >= 8 for y in chosen):
            chosen.append(x)
            if len(chosen) == 8:
                break
    return left, w, {x: math.log(max(0.01, float(quality[x]))) for x in chosen}


def crop_graph(width, cuts, min_span):
    points = [0, *sorted(cuts), width]
    # Discard only intervals that cannot reach the last boundary with feasible widths.
    suffix = {width}
    edges = {}
    for a in reversed(points[:-1]):
        next_points = [
            b
            for b in points
            if b in suffix
            and (min_span <= b - a <= 110 or a == 0 and b == width and width < min_span)
        ]
        if next_points:
            edges[a] = next_points
            suffix.add(a)
    if 0 not in suffix:
        return {}
    reachable = {0}
    out = {}
    for a in points[:-1]:
        if a in reachable and a in edges:
            out[a] = edges[a]
            reachable.update(edges[a])
    return out


def normalize_crop(array):
    # Isolate faint marks before running the same white-canvas geometry as full inputs.
    from sig_preprocess_v4 import prepare_image_v4

    ink = 255 - array
    marked = ink[ink > 5]
    if marked.size:
        level = max(1, float(np.percentile(marked, 95)))
        array = np.rint(
            255 - np.clip(ink.astype(np.float32) * (245 / level), 0, 255)
        ).astype(np.uint8)
    return prepare_image_v4(Image.fromarray(array))


@torch.inference_mode()
def recognize_crops(p, pictures, width, capacity):
    """All admissible crops of a single short image are recognized in the same forward."""
    if not pictures:
        return []
    from sig_decoders_v4_1 import row_logz

    sizes = [min(width // 8, math.ceil(im.shape[1] / 8) + 2) for im in pictures]
    data = np.zeros((capacity, 48, width), dtype=np.float32)
    for j, im in enumerate(pictures):
        data[j, :, : im.shape[1]] = im.astype(np.float32) / 127.5 - 1
    pixels = (
        torch.from_numpy(data)
        .to(p.device)[:, None]
        .expand(-1, 3, -1, -1)
        .contiguous(memory_format=torch.channels_last)
    )
    lengths = torch.tensor([*sizes, *([1] * (capacity - len(sizes)))], device=p.device)
    with torch.autocast(
        p.device.type, dtype=torch.bfloat16, enabled=p.device.type == "cuda"
    ):
        encoded, _ = p.model.encode_pixels(pixels, lengths)
        logits = p.model.ctc_head(encoded[:, : width // 8].contiguous())[
            : len(pictures)
        ]
    scores = singleton_scores(logits, row_logz(logits), lengths[: len(pictures)])
    ids, values = singleton_topk(scores)
    return [
        list(zip(row_ids, row_vals))
        for row_ids, row_vals in zip(ids.tolist(), values.tolist())
    ]


def singleton_topk(scores):
    # Preserve class-ID order even when a tie straddles the Kth position.
    ids = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :K]
    return ids, scores.gather(1, ids)


def recognize_graphs(p, pending):
    # Fixed physical shape gives each span the same convolution kernels in single and batched
    # deployment. A group may share a forward, but all spans of each image stay together.
    buckets = {}
    for i, (parts, spans, _, _) in pending.items():
        width = max(320, math.ceil(max(pic.shape[1] for pic in parts) / 64) * 64)
        capacity = 32 if len(spans) <= 32 else 48
        buckets.setdefault((width, capacity), []).append(i)
    result = {}
    for (width, capacity), items in buckets.items():
        groups = [[]]
        used = 0
        for i in items:
            n = len(pending[i][0])
            if used + n > capacity:
                groups.append([])
                used = 0
            groups[-1].append(i)
            used += n
        for group in groups:
            top = iter(
                recognize_crops(
                    p, [pic for i in group for pic in pending[i][0]], width, capacity
                )
            )
            for i in group:
                _, spans, w, cuts = pending[i]
                graph = {}
                for a, b in spans:
                    graph.setdefault(a, []).append((b, next(top)))
                result[i] = graph, w, cuts
    return result


@lru_cache(maxsize=3)
def load_prior(path):
    from sig_decoders_v4_1 import load_language_prior

    return load_language_prior(path)


def transition(prior, prev, char, mode):
    uni = prior["unigram"].get(char, prior["floor_logp"])
    value = (
        prior["bigram"]
        .get(prev, {})
        .get(char, uni + prior["unseen_transition_log_ratio"].get(prev, 0.0))
    )
    if mode == "signature":
        if not prev:
            value += (
                prior["surname_log_bonus"] if char in prior["common_surnames"] else 0.0
            )
        else:
            value += prior["given_log_bonus_by_char"].get(
                char, prior["given_log_bonus_unseen"]
            )
    return value


def frame_graph(v, row):
    """Use consecutive CTC emission spans as units, keeping plausible alternatives for each."""
    size = int(v.sizes[row])
    labels = v.ids[row, :size, 0]
    starts = np.flatnonzero((labels != 0) & (labels != np.r_[-1, labels[:-1]]))
    if not len(starts):
        return {}, 0
    centers = []
    for start in starts:
        stop = int(start) + 1
        while stop < size and labels[stop] == labels[start]:
            stop += 1
        centers.append(int(start + np.argmax(v.probs[row, start:stop, 0])))
    breaks = [0, *[(a + b + 1) // 2 for a, b in zip(centers, centers[1:])], size]
    out = {}
    for j, center in enumerate(centers):
        ids = v.ids[row, center]
        probs = v.probs[row, center]
        choices = [(int(k), float(s)) for k, s in zip(ids, probs) if k][:K]
        out[breaks[j]] = [(breaks[j + 1], choices)]
    return out, size


@dataclass(frozen=True)
class State:
    end: int
    seq: tuple
    visual: float
    boundary: float
    prior: float
    causal: float
    components: int
    rank: float


def text(p, seq):
    return "".join(p.chars[token] for token in seq)


def prefix_paths(p, v, graphs, mode, params, prior):
    from sig_decoders_v4_1 import prefix_conditionals

    active = {i: [State(0, (), 0.0, 0.0, 0.0, 0.0, 0, 0.0)] for i in graphs}
    completed = {i: {} for i in graphs}
    traces = {i: [] for i in graphs}
    depth = 0
    while active:
        depth += 1
        requests = []
        steps = []
        for i, states in active.items():
            graph, width, cuts = graphs[i]
            for s in states:
                choices = graph.get(s.end, ())
                if choices:
                    steps.append((i, s, choices))
                    requests.append(
                        (i, s.seq, sorted({k for _, alt in choices for k, _ in alt}))
                    )
        if not requests:
            break
        # The initial step uses the initial-character prior. Deeper levels use full-image memory.
        use_causal = depth > 1
        next_tokens = [{} for _ in requests]
        conditional = [
            j
            for j, (i, _, _) in enumerate(requests)
            if use_causal and (mode == "signature" or v.ink[i * v.views] > 52)
        ]
        if conditional:
            distributions = prefix_conditionals(
                p, v, [requests[j] for j in conditional]
            )
            for j, distribution in zip(conditional, distributions):
                next_tokens[j] = distribution
        proposed = {i: {} for i in active}
        for (i, s, choices), dist in zip(steps, next_tokens):
            graph, width, cuts = graphs[i]
            narrow = int(v.ink[i * v.views]) <= 52
            alpha = 0.0 if narrow else params["alpha"]
            for end, alt in choices:
                piece = (end - s.end) / width
                cut = s.boundary + cuts.get(end, 0.0)
                for token, probability in alt:
                    seq = (*s.seq, token)
                    visual = s.visual + piece * probability
                    lang = s.prior + transition(
                        prior, p.chars[s.seq[-1]] if s.seq else "", p.chars[token], mode
                    )
                    causal = s.causal + (dist["scores"][token] if dist else 0.0)
                    score = visual + params.get("beta_cut", 0.35) * cut + alpha * lang
                    score += 0.20 * causal / max(1, depth - 1)
                    count = s.components + int(
                        (mode == "signature" or not narrow)
                        and component(p.chars[token])
                    )
                    score -= COMPONENT_PENALTY * count
                    state = State(end, seq, visual, cut, lang, causal, count, score)
                    dest = completed[i] if end == width else proposed[i]
                    key = seq if end == width else (end, seq)
                    if key not in dest or score > dest[key].rank:
                        dest[key] = state
        active = {}
        for i, states in proposed.items():
            live = sorted(states.values(), key=lambda s: (-s.rank, s.seq, s.end))[:BEAM]
            ended = [s for s in completed[i].values() if len(s.seq) == depth]
            keep = sorted([*live, *ended], key=lambda s: (-s.rank, s.seq, s.end))[:BEAM]
            if keep:
                traces[i].append(
                    {
                        "step": depth,
                        "prefixes": list(dict.fromkeys(text(p, s.seq) for s in keep))[
                            :3
                        ],
                    }
                )
            if live:
                active[i] = live
    return completed, traces


@torch.inference_mode()
def progressive_search(p, v, arrays, beams, mode, params, *, top_k=5):
    from sig_decoders_v4_1 import exact_scores, attn_scores

    if v.views not in (1, 6):
        raise ValueError("Progressive verification supports the single view or the six-view set")
    minimum = int(params["min_span"])
    graphs, chosen, traces, kinds, pending = {}, {}, {}, {}, {}
    if not hasattr(v, "_progressive_graphs"):
        v._progressive_graphs = {}
    cached = v._progressive_graphs
    fast_to_complete = []
    for i, (array, beam) in enumerate(zip(arrays, beams, strict=True)):
        row = i * v.views
        size = int(v.sizes[row])
        w = int(v.ink[row])
        clear = (
            w <= 52
            and len(beam) >= 2
            and len(beam[0][0]) == 1
            and v.greedy[row] == beam[0][0]
            and beam[0][1] - beam[1][1] >= 4.0
        )
        if clear:
            choices = [(seq, score) for seq, score in beam if len(seq) == 1]
            chosen[i] = {seq: None for seq, _ in choices}
            if len(chosen[i]) < 2:
                fast_to_complete.append(i)
            traces[i] = [{"step": 1, "prefixes": [text(p, s) for s, _ in choices[:3]]}]
            kinds[i] = "confident_single_span"
            continue
        cache_key = (row, id(array), minimum)
        if cache_key in cached:
            kind, graph = cached[cache_key]
            kinds[i] = kind
            if graph:
                graphs[i] = graph
            else:
                chosen[i], traces[i] = {(): None}, []
            continue
        edges = {}
        if 0 < w <= MAX_SHORT:
            left, w, cuts = boundaries(array, v.blank[row, :size], v.ids[row, :size, 0])
            edges = crop_graph(w, cuts, minimum) if w else {}
        if edges:
            spans = [(a, b) for a, ends in edges.items() for b in ends]
            parts = [normalize_crop(array[:, left + a : left + b]) for a, b in spans]
            pending[i] = parts, spans, w, cuts
            kinds[i] = "crop_prefix"
            continue
        else:
            graph, end = frame_graph(v, row)
            if graph:
                graphs[i] = graph, end, {}
            else:
                chosen[i], traces[i] = {(): None}, []
            kinds[i] = "frame_prefix"
        cached[cache_key] = (kinds[i], graphs.get(i))
    if fast_to_complete:
        # A high-margin prefix beam may contain just one singleton. Recover exact alternative
        # characters on the already encoded full span so that N16 still receives two proposals.
        rows = [i * v.views for i in fast_to_complete]
        ids = torch.tensor(rows, device=p.device)
        sizes = torch.tensor(v.sizes[rows], device=p.device)
        scores = singleton_scores(
            v.logits.index_select(0, ids), v.logz.index_select(0, ids), sizes
        )
        for i, tokens in zip(fast_to_complete, singleton_topk(scores)[0].tolist()):
            chosen[i].update({(token,): None for token in tokens})
            traces[i] = [
                {"step": 1, "prefixes": [text(p, (token,)) for token in tokens[:3]]}
            ]
    for i, graph in recognize_graphs(p, pending).items():
        graphs[i] = graph
        cached[(i * v.views, id(arrays[i]), minimum)] = kinds[i], graph
    found, trace = prefix_paths(
        p, v, graphs, mode, params, load_prior(str(p.prior_path))
    )
    traces.update(trace)
    for i, states in found.items():
        # Limit expensive whole-string verification after complete-coverage prefix search.
        candidates = sorted(states.values(), key=lambda s: (-s.rank, s.seq))[:BEAM]
        chosen[i] = {s.seq: s for s in candidates}
        if not candidates:
            raise RuntimeError(
                "Reachable segmentation graph produced no complete sequence"
            )
    unions = [list(chosen[i]) for i in range(len(arrays))]
    exact = exact_scores(p, v, unions, mode, [v.views == 6] * len(arrays))
    attn = attn_scores(p, v, unions) if params["lambda"] else [{} for _ in arrays]
    result = []
    for i, seqs in enumerate(unions):
        width = int(v.ink[i * v.views])
        alpha = 0.0 if width <= 52 else params["alpha"]
        gamma = 0.0 if width <= 52 else params["gamma"]
        ranks = []
        for seq in seqs:
            _, combined, prior = exact[i][seq]
            state = chosen[i][seq]
            segment = (
                (state.visual + params.get("beta_cut", 0.35) * state.boundary)
                if state
                else 0.0
            )
            score = (combined + alpha * prior) / (((5 + len(seq)) / 6) ** gamma)
            score += params.get("seg_weight", 0.65) * segment + params["lambda"] * attn[
                i
            ].get(seq, 0.0)
            score -= params["eta"] * max(0, len(seq) - max(1, width // 20))
            if mode == "signature" or width > 52:
                score -= COMPONENT_PENALTY * sum(component(p.chars[t]) for t in seq)
            if math.isfinite(score):
                ranks.append((seq, float(score)))
        if not ranks:
            # A crop path may require more CTC frames than available, e.g. consecutive duplicates.
            # The emergency fallback still receives calibrated multi-view optical evidence.
            fallback = [
                list(dict.fromkeys(seq for seq, _ in beams[j])) if j == i else []
                for j in range(len(arrays))
            ]
            scores = exact_scores(p, v, fallback, mode, [v.views == 6] * len(arrays))[i]
            verification = attn_scores(p, v, fallback)[i] if params["lambda"] else {}
            ranks = []
            for seq, (_, combined, lp) in scores.items():
                score = (combined + alpha * lp) / (((5 + len(seq)) / 6) ** gamma)
                score += params["lambda"] * verification.get(seq, 0.0) - params[
                    "eta"
                ] * max(0, len(seq) - max(1, width // 20))
                if mode == "signature" or width > 52:
                    score -= COMPONENT_PENALTY * sum(component(p.chars[t]) for t in seq)
                if math.isfinite(score):
                    ranks.append((seq, float(score)))
            kinds[i] = "whole_prefix_fallback"
        ranks.sort(key=lambda x: (-x[1], x[0]))
        if len(ranks) and traces[i]:
            traces[i][-1]["final"] = text(p, ranks[0][0])
        # The local channel is independent of full-image CTC/attention. Scale every completed
        # covering alignment against the best local path of this image; a missing path contributes zero.
        aligned = {
            h: st.visual
            + params["beta_cut"] * st.boundary
            - COMPONENT_PENALTY * st.components
            for h, st in found.get(i, {}).items()
        }
        best_local = max(aligned.values(), default=0.0)
        affinity = {
            h: math.exp(max(-30.0, score - best_local)) for h, score in aligned.items()
        }
        result.append(
            {
                "local_alignment": affinity,
                "ids_ranked": ranks[: max(1, top_k)],
                "trace": traces[i],
                "early_exit": kinds[i] == "confident_single_span",
                "score_kind": kinds[i],
            }
        )
    return result
