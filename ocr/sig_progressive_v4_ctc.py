"""Exact singleton CTC probabilities for the complete vocabulary, in parallel over classes."""
import torch


def singleton_scores(logits, logz, sizes):
    if logits.is_cuda:
        from sig_progressive_v4_kernel import compute
        return compute(logits, logz, sizes)
    # A single output symbol permits exactly three consecutive states: blank, symbol, blank.
    logp = logits.float() - logz[..., None]
    batch, time, classes = logp.shape
    before = torch.zeros(batch, 1, device=logits.device)
    symbol = before.new_full((batch, classes), -torch.inf)
    after = symbol.clone()
    for step in range(time):
        active = (step < sizes)[:, None]
        blank = logp[:, step, :1]
        new_after = torch.logaddexp(after, symbol) + blank
        new_symbol = torch.logaddexp(before, symbol) + logp[:, step]
        before = torch.where(active, before + blank, before)
        symbol = torch.where(active, new_symbol, symbol)
        after = torch.where(active, new_after, after)
    scores = torch.logaddexp(symbol, after)
    scores[:, 0] = -torch.inf
    return scores
