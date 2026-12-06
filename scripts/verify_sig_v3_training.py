"""Verify the V3 training records, initialization, data exposure and locked EMA weights."""
import hashlib
import json
import math
from pathlib import Path
import sys
import tarfile

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sig_model_v3 import load_v3
from train import write_json


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(observed, expected):
    if observed != expected:
        raise ValueError(f"Expected {expected!r}, observed {observed!r}")


def main():
    torch.set_num_threads(2)
    run = ROOT / "artifacts/sig_v3"
    mixed = ROOT / "artifacts/hwdb12_mix/model.pt"
    m = torch.load(mixed, weights_only=True, map_location="cpu")
    warm = read(run / "protocol/warm_start.json")
    require(warm["mixed_sha256"], sha(mixed))
    require(warm["max_abs_logits_difference"], 0.0)
    require(warm["max_abs_encoded_difference"], 0.0)
    archive = run / "protocol/training_sources.tar.gz"
    with tarfile.open(archive) as src:
        archived = {member.name: hashlib.sha256(src.extractfile(member).read()).hexdigest() for member in src}
    if archived["train_sig_v3.py"] != sha(ROOT/"train_sig_v3.py") or archived["sig_model_v3.py"] != sha(ROOT/"sig_model_v3.py"):
        raise ValueError("Delivered V3 training source differs from run")
    stages = {}
    previous = mixed
    val_sources = None
    for stage, folder, epochs in [(3, "stage3_e2e_transformer", 14), (4, "stage4_hybrid_attn", 7)]:
        path = run / folder
        proto = read(path / "protocol.json")
        lock = read(path / "selection.json")
        history = read(path / "history.json")
        weight = path / "model.pt"
        require(sha(weight), lock["checkpoint_sha256"])
        require(sha(path / "protocol.json"), lock["protocol_sha256"])
        require(sha(previous), proto["init_sha256"])
        require(proto["mixed_teacher_sha256"], sha(mixed))
        require(proto["code_sha256"]["archived_files"], archived)
        require(proto["code_sha256"]["archive_sha256"], sha(archive))
        require((proto["head_l2"], proto["distillation"]["weight"]), (.02, .10))
        require((lock["completed_epochs"], len(history), lock["optimizer_updates"]), (epochs, epochs, epochs*750))
        require(lock["example_exposures"], epochs * 750 * 48)
        if val_sources is not None:
            require(proto["validation_manifests"], val_sources)
        val_sources = proto["validation_manifests"]
        expected_rows = {"lines": 4114, "short": 2700, "single": 2700, "names": 800}
        domain_counts = {"lines": 10500, "signatures": 7500, "phrases": 6000, "chars_and_shorts": 12000}
        version_counts = {"1.0": 6000, "1.1": 3600, "1.2": 2400}
        for index, record in enumerate(history, 1):
            require(record["epoch"], index)
            require(record["domain_exposures"], domain_counts)
            require(record["version_exposures"], version_counts)
            val = record["validation"]
            require({key: v["rows"] for key,v in val.items()}, expected_rows)
            components = [val[k]["edits"] / val[k]["chars"] for k in ["lines", "short"]]
            components.extend(1 - val[k]["exact"] / val[k]["rows"] for k in ["single", "names"])
            if abs(sum(components)/4 - record["score"]) > 1e-12:
                raise ValueError("Four-domain objective differs from counts")
            values = [record["score"], record["train_ctc"], record["char_teacher_kl_T2"], record["head_squared_distance"]]
            if stage == 4:
                values.append(record["train_ce"])
            if not all(math.isfinite(v) for v in values):
                raise ValueError("Training or score contains a non-finite value")
        best = min(history, key=lambda r: (r["score"], r["attention_nll_tiebreak"], r["epoch"]))
        require((best["epoch"],best["score"],best["validation"]),
                (lock["selected_epoch"],lock["selection_score"],lock["selected_validation"]))
        bundle = torch.load(weight, map_location="cpu", weights_only=True)
        model, chars, _ = load_v3(bundle, "cpu")
        require((len(chars),bundle["selected_epoch"],model.arch_version), (18385,best["epoch"],f"sig_v3_stage{stage}"))
        require(sum(p.numel() for p in model.parameters()), lock["model_parameters"])
        # All mixed residual parameters stay bitwise unchanged through both stages.
        frozen = 0
        for key, value in m["state"].items():
            if key.startswith(("projection.", "transformer.")):
                require(torch.equal(value,bundle["state"]["mixed_" + key]), True)
                frozen += value.numel()
        head = model.base.head.head.weight.detach().float()
        original = m["state"]["base.head.head.weight"].float()
        relative = (head-original).norm() / original.norm()
        stages[str(stage)] = {"checkpoint_sha256": sha(weight), "selected_epoch": best["epoch"], "optimizer_updates": epochs*750,
                              "completed_exposures": {n:c*epochs for n,c in domain_counts.items()},
                              "through_selected_epoch": {n:c*best["epoch"] for n,c in domain_counts.items()},
                              "frozen_mixed_adapter_parameters_verified": frozen, "classifier_weight_relative_L2": float(relative),
                              "four_domain_objective": best["score"], "stage_wall_seconds": lock["stage_wall_seconds"],
                              "peak_allocated_bytes": lock["peak_gpu_allocated_bytes"]}
        previous = weight
    result = {"mixed_initialization": sha(mixed), "source_archive_sha256": sha(archive), "stages": stages,
              "checks": ["mixed CPU logit equality", "strict CPU checkpoint load", "archived training source",
                         "per-epoch actual domain and GNT version counts", "full validation metric from raw counts",
                         "earliest best EMA", "bitwise frozen mixed adapter", "training finite through all 21 epochs"]}
    write_json(run/"protocol/training_verification.json", result)
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
