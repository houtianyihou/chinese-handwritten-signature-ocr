"""Replay canonical short-sequence causal decoder kernels without per-layer Python launches."""

import threading
import torch


def replay(p, name, tensors, fn, eligible):
    if p.device.type != "cuda" or not eligible:
        return fn(*tensors)
    stream = torch.cuda.current_stream(p.device).cuda_stream
    key = (name, stream, tuple((tuple(t.shape), t.dtype) for t in tensors))
    guard = p.__dict__.setdefault("_graph_guard", threading.RLock())
    with guard:
        cache = p.__dict__.setdefault("_v4_graph", {})
        if key not in cache:
            if len(cache) < 24:
                cache[key] = None
            return fn(*tensors)
        if cache[key] is None:
            static = [x.clone() for x in tensors]
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, capture_error_mode="thread_local"):
                outputs = fn(*static)
            cache[key] = (g, static, outputs)
        graph, static, outputs = cache[key]
        for target, tensor in zip(static, tensors):
            target.copy_(tensor)
        graph.replay()
        return tuple(t.clone() for t in outputs)
