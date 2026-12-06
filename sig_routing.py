"""Select the exact validated model for interactive deployment."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
RUN=ROOT/"artifacts/sig_v2"


def validation_winner():
    """Resolve the immutable validation winner after all stage selections are complete."""
    path=RUN/"protocol/evaluation_lock.json"
    lock=json.loads(path.read_text())
    winner=lock["winner"]
    relatives={"pretrained":"artifacts/model.pt", "hwdb2":"artifacts/model.pt",
               "mixed":"artifacts/hwdb12_mix/model.pt", "stage1":"artifacts/hwdb12_mix/model.pt",
               "stage3":"artifacts/sig_v2/stage3_e2e_transformer/model.pt",
               "stage4":"artifacts/sig_v2/stage4_hybrid_attn/model.pt"}
    checkpoint=ROOT/relatives[winner]
    identity=lock["identities"][winner]
    files={"checkpoint_sha256":checkpoint}
    if winner in {"stage1","stage3","stage4"}:
        files["priors_sha256"]=RUN/"priors_from_train.json"
        files["stage1_decoder_sha256"]=RUN/"stage1_decode/selection.json"
    if winner=="stage4":
        files["stage4_decoder_sha256"]=RUN/"stage4_hybrid_attn/decode_selection.json"
    for field,file in files.items():
        if hashlib.sha256(file.read_bytes()).hexdigest()!=identity[field]:
            raise ValueError(f"Validation winner has a different {field}: {file}")
    return winner,checkpoint


