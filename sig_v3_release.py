"""Shared checkpoint and web/CLI defaults for the validated V3 decoding release."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts/sig_v3"
HYBRID = OUT / "stage4_hybrid_attn/model.pt"
SELECTION = OUT / "decode/selection.json"
DECODERS = ("greedy", "beam", "best_of_n")


def hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as fp:
        for block in iter(lambda: fp.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def selected():
    record = json.loads(SELECTION.read_text())
    if hash_file(HYBRID) != record["checkpoint_sha256"]:
        raise ValueError("V3 model differs from the validation selection")
    if hash_file(OUT / "priors_from_train.json") != record["priors_sha256"]:
        raise ValueError("V3 priors differ from the validation selection")
    return record


def defaults(selection, decode=None, num_candidates=None):
    algorithm = decode or selection["winner_decode"]
    if algorithm not in DECODERS:
        raise ValueError("Unknown decoder")
    if num_candidates is None:
        winner_n = selection.get("winner_num_candidates")
        num_candidates = (winner_n or 16) if decode is None else 16
    if not isinstance(num_candidates, int) or not 1 <= num_candidates <= 64:
        raise ValueError("候选数应为 1 至 64 之间的整数")
    return algorithm, num_candidates
