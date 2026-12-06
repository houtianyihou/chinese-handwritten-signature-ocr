"""Verify historical tuple/CLI semantics for both legacy checkpoints on one validation name."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from infer import load_predictor, predict_image


def main():
    row=json.loads((ROOT/"data/sig_v2/val_names.jsonl").read_text().splitlines()[0])
    records={}
    for relative in ("artifacts/model.pt","artifacts/hwdb12_mix/model.pt"):
        path=ROOT/relative
        predictor=load_predictor(path,"cuda")
        with Image.open(ROOT/row["image"]) as image:
            prediction=predict_image(predictor,image)
        completed=subprocess.run([sys.executable,"infer.py",row["image"],"--checkpoint",relative,
                                  "--mode","legacy","--device","cuda"],cwd=ROOT,
                                 capture_output=True,text=True,check=True)
        cli=json.loads(completed.stdout)["text"]
        if not isinstance(predictor,tuple) or cli!=prediction:
            raise RuntimeError("Legacy model load/decode mismatch for "+relative)
        records[relative]={"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                           "model_class":predictor[0].__class__.__name__,"backward_compatible_tuple":True,
                           "input":row["image"],"source":"val_names","reference":row["text"],"mode":"legacy",
                           "api_prediction":prediction,"cli_prediction":cli}
    destination=ROOT/"artifacts/sig_v2/deployment/legacy_compatibility.json"
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(records,ensure_ascii=False,indent=2)+"\n")
    print(destination)


if __name__=="__main__":
    main()
