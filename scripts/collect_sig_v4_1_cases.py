"""Publish 58 fully paired cases once their formal small-domain shards are complete."""
import gzip
import json
from sig_v4_1_protocol import EVAL, V4, LOCK, sha, store
from lock_sig_v4_1 import verify
from eval_sig_v4 import test_rows
from summarize_sig_v4_1 import payload, ALL


def main():
    lock=verify()
    casebook={}
    for task in ("names","msds"):
        expected=test_rows(task)
        old,gold=payload(V4/"test"/task/"000000.json",lock["historical_lock_sha256"])
        new,recent=payload(EVAL/task/"000000.json",sha(LOCK))
        assert old["images"]==new["images"]==len(expected)
        rows=[]
        with gzip.open(gold,"rt") as a,gzip.open(recent,"rt") as b:
            for entry,v4,v41 in zip(expected,map(json.loads,a),map(json.loads,b),strict=True):
                key=[entry["image"],str(entry["writer"]),entry["text"]]
                assert key==v4[:3]==v41[:3]
                rows.append({"image":key[0],"writer":key[1],"text":key[2],"kind":entry.get("kind"),**dict(zip(ALL,v4[3:]+v41[3:],strict=True))})
        casebook[task]=rows
    store(EVAL/"signature_cases.json",casebook)
    print(sum(map(len,casebook.values())),"fully reconciled signature probes",sha(EVAL/"signature_cases.json"))


if __name__=="__main__":
    main()
