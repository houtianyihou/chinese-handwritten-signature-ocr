"""One program per vocabulary row; the reduction tree is independent of request batching."""

from pathlib import Path

import torch
import triton
import triton.language as tl

from contextlib import contextmanager
from threading import RLock

_CACHE_LOCK = RLock()
_CACHE = str(Path(__file__).resolve().parent / "artifacts/sig_v4_1/runtime/triton")


@contextmanager
def cache_scope():
    # A service may load older decoders in the same process. Restore their kernel-cache setting.
    with _CACHE_LOCK:
        previous = triton.knobs.cache.dir
        try:
            triton.knobs.cache.dir = _CACHE
            yield
        finally:
            triton.knobs.cache.dir = previous


@triton.jit
def _log_normalizer(values, answer, classes: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    x = tl.load(
        values + row * classes + col, mask=col < classes, other=-float("inf")
    ).to(tl.float32)
    maximum = tl.max(x, axis=0)
    total = tl.sum(tl.exp(x - maximum), axis=0)
    tl.store(answer + row, maximum + tl.log(total))


@cache_scope()
def cuda_row_logz(tensor):
    values = tensor.contiguous()
    classes = values.shape[-1]
    out = torch.empty(values.shape[:-1], dtype=torch.float32, device=values.device)
    _log_normalizer[(out.numel(),)](
        values, out, classes, triton.next_power_of_2(classes), num_warps=8
    )
    return out


@triton.jit
def _norm_keys(
    values,
    answer,
    keys,
    classes: tl.constexpr,
    block: tl.constexpr,
    tie_scale: tl.constexpr,
    half: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    raw = tl.load(values + row * classes + col, mask=col < classes, other=-float("inf"))
    x = raw.to(tl.float32)
    maximum = tl.max(x, axis=0)
    total = tl.sum(tl.exp(x - maximum), axis=0)
    tl.store(answer + row, maximum + tl.log(total))
    if half:
        bits = raw.to(tl.int16, bitcast=True).to(tl.int32)
        numeric = tl.where(bits < 0, -32768 - bits, bits)
    else:
        bits = raw.to(tl.int32, bitcast=True).to(tl.int64)
        numeric = tl.where(bits < 0, -2147483648 - bits, bits)
    key = numeric * tie_scale + (tie_scale - 1 - col)
    tl.store(keys + row * classes + col, key, mask=col < classes)


@cache_scope()
def cuda_norm_keys(tensor):
    """Return row-normalizers and exact sortable (logit,-token_id) integer keys."""
    values = tensor.contiguous()
    classes = values.shape[-1]
    half = values.element_size() == 2
    dtype = torch.int32 if half else torch.int64
    keys = torch.empty_like(values, dtype=dtype)
    out = torch.empty(values.shape[:-1], dtype=torch.float32, device=values.device)
    block = triton.next_power_of_2(classes)
    _norm_keys[(out.numel(),)](
        values, out, keys, classes, block, block, half, num_warps=8
    )
    return out, keys
