"""Resolve the model and the independently selected general/signature decoding settings."""
import json
from pathlib import Path
from sig_v3_release import hash_file

OUT = Path(__file__).resolve().parent / "artifacts/sig_v4"
HYBRID = OUT / "stage4_hybrid_attn/model.pt"
SELECTION = OUT / "decode/selection.json"
DECODERS = ("greedy", "beam", "progressive", "best_of_n")


def selected():
    record = json.loads(SELECTION.read_text())
    if record["checkpoint_sha256"] != hash_file(HYBRID):
        raise ValueError("V4 checkpoint checksum mismatch")
    if record["priors_sha256"] != hash_file(OUT / "priors_from_train.json"):
        raise ValueError("V4 prior checksum mismatch")
    return record


def defaults(record, mode, decode=None, num_candidates=None):
    choice = record["modes"][mode]
    algorithm = decode or choice["winner_decode"]
    if algorithm not in DECODERS:
        raise ValueError(f"Unknown V4 algorithm {algorithm!r}")
    n = num_candidates if num_candidates is not None else ((choice.get("winner_num_candidates") or 16) if decode is None else 16)
    if algorithm == "best_of_n" and n not in (8,16):
        raise ValueError("V4 Best-of-N 的候选数应为 8 或 16")
    return algorithm, n


def is_v4_path(path):
    path = Path(path)
    if path == Path("best_v4") or path.resolve() == HYBRID.resolve():
        return True
    if not path.is_file():
        return False
    # Keep the well-known older checkpoints on their original, inexpensive loading path.
    artifacts = OUT.parent
    if path.resolve() == artifacts / "model.pt" or any(parent in path.resolve().parents for parent in
            (artifacts / "sig_v3", artifacts / "sig_v2", artifacts / "hwdb12_mix")):
        return False
    import torch
    metadata = torch.load(path, map_location="meta", weights_only=True)
    return metadata.get("arch_version") == "sig_v4_stage4"
