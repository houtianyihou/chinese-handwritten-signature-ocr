"""Select a decoding policy independently of the frozen V4 network."""
import json
from pathlib import Path

from sig_v3_release import hash_file
from sig_v4_release import HYBRID, DECODERS, defaults, is_v4_path

ALIAS = Path("best_v4_1")
OUT = HYBRID.parents[2] / "sig_v4_1"
SELECTION = OUT / "decode/selection.json"
PRIORS = HYBRID.parents[1] / "priors_from_train.json"


def selected():
    record = json.loads(SELECTION.read_text(encoding="utf-8"))
    if not record.get("official"):
        raise ValueError("Expected the official V4.1 validation selection")
    if record["checkpoint_sha256"] != hash_file(HYBRID) or record["priors_sha256"] != hash_file(PRIORS):
        raise ValueError("V4.1 requires the frozen V4 checkpoint and training prior")
    return record


def components(checkpoint):
    """Explicit V4.1 opt-in. An existing V4 model path retains its original decoding."""
    if Path(checkpoint) == ALIAS:
        import sig_decoders_v4_1 as decoder
        import sig_v4_1_release as release
        return release, decoder
    if is_v4_path(checkpoint):
        import sig_decoders_v4 as decoder
        import sig_v4_release as release
        return release, decoder
    return None
