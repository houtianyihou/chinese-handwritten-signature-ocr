"""Fetch and verify the public PP-OCRv5 mobile recognition checkpoint and vocabulary."""
import argparse
import hashlib
import shutil
from pathlib import Path
from urllib.request import urlopen

RELEASE = "PaddlePaddle/PP-OCRv5_mobile_rec_safetensors"
SHA256 = {
    "config.json": "e33ccc6f68b0e710bbc5116b38995d8430f4ead7f6e15e745325e844cfe463f4",
    "preprocessor_config.json": "66c17f46fe813495d27e2c246de2256b5d7388780b8c87861f0fb47c5043427f",
    "model.safetensors": "0bce74901be5dc8aef6d62a09eef40e46d9687fe7b087b37639e80f5d80219a3",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/pretrained/ppocrv5"))
    parser.add_argument("--mirror", choices=["huggingface", "modelscope"], default="modelscope")
    args = parser.parse_args()
    base = (f"https://huggingface.co/{RELEASE}/resolve/main" if args.mirror == "huggingface"
            else f"https://modelscope.cn/models/{RELEASE}/resolve/master")
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, expected in SHA256.items():
        file = args.output / filename
        if file.exists() and hashlib.sha256(file.read_bytes()).hexdigest() == expected:
            continue
        partial = file.with_suffix(file.suffix + ".part")
        with urlopen(f"{base}/{filename}", timeout=120) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
        if hashlib.sha256(partial.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {filename}")
        partial.replace(file)
        print(f"Verified {file}")


if __name__ == "__main__":
    main()
