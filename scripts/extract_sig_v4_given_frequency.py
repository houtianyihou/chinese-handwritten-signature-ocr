"""Extract total given-position character counts from the ChineseNames 2025.8 aggregate release."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

URL = "https://cran.r-universe.dev/ChineseNames/data/givenname/json"
SOURCE = "https://psychbruce.github.io/ChineseNames/"
OUTPUT = Path("configs/sig_v4/given_character_frequency.json")
EXPECTED_SHA = "ae612d6b7b249c8a11bdd3867f69244206dbe8f8850742f01e127e5776aedbdd"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="locally saved, unmodified release JSON")
    args = parser.parse_args()
    raw = args.input.read_bytes() if args.input else urlopen(URL, timeout=60).read()
    if sha256(raw).hexdigest() != EXPECTED_SHA:
        raise ValueError("Download differs from the version used in this experiment")
    source = json.loads(raw)
    counts = {r["character"]: r["n.male"] + r["n.female"] for r in source}
    assert len(counts) == len(source) == 2614 and all(len(x)==1 and n>0 for x,n in counts.items())
    result = {"dataset": "ChineseNames 2025.8, givenname", "creator": "Han-Wu-Shuang Bao",
              "homepage": SOURCE, "doi": "10.32614/CRAN.package.ChineseNames", "download": URL,
              "sha256_source": EXPECTED_SHA, "license": "GPL-3", "license_file": "configs/sig_v4/COPYING-ChineseNames.txt",
              "upstream_scope": "nationwide aggregate counts for given-name characters in the PRC Han household-registered population born 1930–2008 and alive in 2008",
              "aggregation": "sum of published n.male and n.female, all cohorts",
              "character_counts": dict(sorted(counts.items()))}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
