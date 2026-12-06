"""Single-view prefix candidates with exact CTC and length-mean causal rescoring for checkpoint selection."""
import ctypes as ct
import hashlib
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
from rapidfuzz.distance import Levenshtein
import torch
import torch.nn.functional as F

from infer import decode, image_groups
from sig_decoders import NativeCTC, exact_scores

ROOT = Path(__file__).resolve().parent
K = 3
ATTENTION = 0.25


class ValidationCTC(NativeCTC):
    def __init__(self, classes):
        # Use the audited native operations and build only in the V4 training directory.
        src = ROOT / "ctc_prefix_v3.cpp"
        runtime = ROOT / "artifacts/sig_v4/runtime"
        runtime.mkdir(exist_ok=True, parents=True)
        dest = runtime / ("training_ctc_" + hashlib.sha256(src.read_bytes()).hexdigest()[:16] + ".so")
        if not dest.exists():
            temp = dest.with_suffix(f".{os.getpid()}.part")
            subprocess.run(["c++","-O3","-std=c++17","-fPIC","-shared","-fopenmp",str(src),"-o",str(temp)],check=True)
            temp.replace(dest)
        self.lib = ct.CDLL(str(dest))
        p, i, f = ct.c_void_p, ct.c_int, ct.c_float
        self.lib.make_priors.argtypes = [i,p,p,p,p,i,p,p]
        self.lib.make_priors.restype = p
        self.lib.free_priors.argtypes = [p]
        self.lib.free_priors.restype = None
        self.lib.decode_batch.argtypes = [p,i,i,i,i,i,p,p,p,p,p,p,f,f,f,p,p,p,p]
        self.lib.decode_batch.restype = None
        self.lib.candidate_priors.argtypes = [p,i,i,i,p,p,p,p]
        self.lib.candidate_priors.restype = None
        self.lib.exact_candidates.argtypes = [i,i,i,i,p,p,p,p,p]
        self.lib.exact_candidates.restype = None
        zero = np.zeros(classes, dtype=np.float32)
        dummy = np.zeros(1, dtype=np.uint64)
        self.handle = self.lib.make_priors(classes, *([zero.ctypes.data]*4), 0, dummy.ctypes.data, zero.ctypes.data)


def teacher_batch(model, labels, device):
    width = max(map(len, labels)) + 1
    tokens = np.zeros((2, len(labels), width), dtype=np.int64)
    tokens[0,:,0] = model.decoder.bos
    tokens[1,:,:] = -100
    for i, seq in enumerate(labels):
        n = len(seq)
        tokens[0,i,1:n+1] = seq
        tokens[1,i,:n] = seq
        tokens[1,i,n] = model.decoder.eos
    return torch.from_numpy(tokens).to(device)


def mean_causal_nll(model, memory, lens, labels, smoothing=0.0):
    tokens, targets = teacher_batch(model, labels, memory.device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model.attention_logits(memory, lens, tokens).float()
    loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="none", ignore_index=-100,
                           label_smoothing=smoothing).reshape_as(targets)
    return loss.sum(1), targets.ne(-100).sum(1)


def rerank(native, model, logits, memory, lens, lengths, chars):
    probs, ids = logits.topk(20, dim=-1)
    logz = logits.logsumexp(-1)
    batch = len(lengths)
    v = SimpleNamespace(ids=ids.int().contiguous().cpu().numpy(), probs=(probs-logz[:,:,None]).contiguous().cpu().numpy(),
                        blank=(logits[:,:,0]-logz).contiguous().cpu().numpy(), sizes=np.array(lengths,np.int32),
                        ink=np.array(lengths,np.int32)*8, views=1, logits=logits, logz=logz)
    beams = native.search(v, np.arange(batch), "general", {"alpha":0., "gamma":0., "eta":0.}, k=K)
    candidates = [[seq for seq,_ in row] for row in beams]
    exact = exact_scores(SimpleNamespace(native=native, device=lens.device), v, candidates, "general", [False]*batch)
    rows = [(i, seq) for i, seqs in enumerate(candidates) for seq in seqs]
    scores = [[] for _ in lengths]
    for first in range(0, len(rows), 24):
        part = rows[first:first+24]
        indices = torch.as_tensor([i for i,_ in part], device=lens.device)
        nll, tokens = mean_causal_nll(model, memory[indices], lens[indices], [seq for _,seq in part])
        means = (-nll/tokens).cpu().tolist()
        for (i, seq), attention in zip(part, means, strict=True):
            scores[i].append((exact[i][seq][0]+ATTENTION*attention, seq))
    winners = [max(row, key=lambda item:item[0])[1] for row in scores]
    acoustic = [max(candidates[i], key=lambda seq: exact[i][seq][0]) for i in range(batch)]
    return ["".join(chars[j] for j in seq) for seq in winners], sum(a != b for a,b in zip(winners,acoustic)), len(rows)


@torch.inference_mode()
def validate(model, valid, chars, stage, native=None):
    model.eval()
    vocab = {c:i for i,c in enumerate(chars) if i}
    metrics = {}
    for name, (rows,images) in valid.items():
        exact = edits = characters = changes = candidates = tokens = 0
        total_nll = 0.
        for indices, pixels, lengths in image_groups(images, batch_size=16 if native else 32):
            lens = torch.tensor(lengths, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                encoded, memory = model.encode_pixels(pixels.cuda().contiguous(memory_format=torch.channels_last), lens)
                logits = model.ctc_head(encoded).float()
            truth = [rows[i]["text"] for i in indices]
            if stage == 4 and name == "names":
                nll, n = mean_causal_nll(model,memory,lens,[[vocab[c] for c in s] for s in truth])
                tokens += int(n.sum())
                total_nll += float(nll.sum())
            if native is None:
                pred = decode(logits.argmax(-1).cpu().tolist(),lengths,chars)
            else:
                pred, changed, count = rerank(native, model, logits, memory, lens, lengths, chars)
                changes += changed
                candidates += count
            for target, actual in zip(truth, pred, strict=True):
                exact += target == actual
                edits += Levenshtein.distance(target, actual)
                characters += len(target)
        metrics[name] = {"rows":len(rows),"chars":characters,"exact":exact,"edits":edits,"cer":edits/characters,
                         "exact_rate":exact/len(rows),"attention_changed_exact_ctc_top1":changes,
                         "scored_candidates":candidates}
        if tokens:
            metrics[name]["attention_teacher_nll_per_token"] = total_nll/tokens
    objective = (metrics["lines"]["cer"]+metrics["short"]["cer"]+1-metrics["single"]["exact_rate"]+1-metrics["names"]["exact_rate"])/4
    return metrics, objective
