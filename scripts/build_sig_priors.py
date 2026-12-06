"""Construct decode priors only from the official HWDB2 training-writer manifest."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import math
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_name_probe import SURNAMES, GIVEN


def main():
    source = ROOT / "data/processed/train.jsonl"
    checkpoint = ROOT / "artifacts/hwdb12_mix/model.pt"
    vocab = torch.load(checkpoint, map_location="cpu", weights_only=True)["characters"]
    valid = set(vocab[1:])
    counts, contexts, pairs = Counter(), Counter(), Counter()
    writers = set()
    num_lines = 0
    for line in source.read_text().splitlines():
        row = json.loads(line)
        if row.get("split", "train") != "train":
            raise ValueError("Expected train manifest")
        writers.add(str(row["writer"]))
        num_lines += 1
        text = row["text"]
        counts.update(ch for ch in text if ch in valid)
        for first, second in zip(text, text[1:]):
            if first in valid and second in valid:
                contexts[first] += 1
                pairs[(first, second)] += 1
    total = sum(counts.values()) + 0.5 * len(vocab[1:])
    floor = math.log(0.5 / total)
    uni = {ch:math.log((n+0.5)/total) for ch,n in counts.items()}
    # 70% unigram + 30% empirical bigram with a four-observation unigram backoff.
    # Store explicit observed transitions, and the ratio to unigram for unseen pairs.
    fallback = {ch: math.log(0.70 + 0.30*4/(n+4)) for ch,n in contexts.items()}
    bigram = {}
    for (first, second), n in sorted(pairs.items()):
        p_uni = math.exp(uni[second])
        p = 0.70*p_uni + 0.30*(n+4*p_uni)/(contexts[first]+4)
        bigram.setdefault(first, {})[second] = round(math.log(p), 7)
    out = {
        "source": "data/processed/train.jsonl", "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "train_lines": num_lines, "train_writers": len(writers), "counted_tokens":sum(counts.values()),
        "vocabulary_size":len(vocab)-1, "unigram_smoothing":0.5, "bigram_mixture":[0.70,0.30],
        "bigram_backoff_pseudocount":4, "floor_logp":floor,"unigram":uni, "bigram":bigram,
        "unseen_transition_log_ratio":fallback, "common_surnames":"".join(sorted(SURNAMES)),
        "common_given":"".join(sorted(GIVEN)), "surname_log_bonus":2.5,"given_log_bonus":1.5,
    }
    path = ROOT / "artifacts/sig_v2/priors_from_train.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out,ensure_ascii=False,separators=(',',':'))+'\n')
    print(path, num_lines,len(writers),len(pairs),flush=True)


if __name__ == "__main__":
    main()
