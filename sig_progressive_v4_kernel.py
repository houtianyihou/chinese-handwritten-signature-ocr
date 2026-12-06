"""Three-state CTC forward over every possible nonblank label in one GPU kernel."""
import triton
import triton.language as tl
import torch


@triton.jit
def _add(x, y):
    high = tl.maximum(x, y)
    return tl.where(high == -float("inf"), high, high + tl.log(1.0 + tl.exp(-tl.abs(x - y))))


@triton.jit
def _single(L, Z, N, OUT, sb, st, sc, zb, zt, C: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    before = 0.0
    symbol = tl.full((BLOCK,), -float("inf"), tl.float32)
    after = tl.full((BLOCK,), -float("inf"), tl.float32)
    for t in range(tl.load(N + b)):
        z = tl.load(Z + b * zb + t * zt)
        base = L + b * sb + t * st
        blank = tl.load(base).to(tl.float32) - z
        prob = tl.load(base + c * sc, mask=c < C, other=-float("inf")).to(tl.float32) - z
        after = _add(after, symbol) + blank
        symbol = _add(symbol, before) + prob
        before += blank
    tl.store(OUT + b * C + c, tl.where(c == 0, -float("inf"), _add(symbol, after)), mask=c < C)


def compute(logits, logz, sizes):
    b, _, classes = logits.shape
    out = torch.empty((b, classes), dtype=torch.float32, device=logits.device)
    _single[(b, triton.cdiv(classes, 128))](logits, logz, sizes, out, *logits.stride(), *logz.stride(), classes, 128)
    return out
