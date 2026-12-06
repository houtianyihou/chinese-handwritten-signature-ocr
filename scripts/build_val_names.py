"""Create the locked signature-name benchmark using only the 82 HWDB validation writers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

from sig_v2_glyphs import (OUT, WRITERS, Glyphs, combine, index_records, load_roster, names_for_writer,
                           quotas, rng_for, save_json, sha_path, vocab, write_rows)


def writer_job(args):
    info,n=args
    rng=rng_for(20261201,"val_names",info["writer"])
    records=index_records(info,vocab())
    glyphs=Glyphs(info,records)
    names=names_for_writer(records,n,rng,True)
    write_rows(OUT,info,"val_names",names,glyphs,rng)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    writers,_=load_roster("val")
    counts=quotas(sorted(writers,key=lambda w:rng_for("quota",w).random()),600)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(writer_job,[(writers[w],counts[w]) for w in writers]))
    path=combine(OUT,"val_names",writers)
    rows=[json.loads(line) for line in path.open()]
    assert len(rows)==600 and {r["writer"] for r in rows}==set(writers)
    report={"samples":len(rows),"writers":len(writers),"distinct_names":len({r["text"] for r in rows}),
            "compact":sum(min(r["gaps"])<0 for r in rows),"with_bridge":sum(r["bridges"]>0 for r in rows),
            "four_chars":sum(len(r["text"])==4 for r in rows),"compound_surname":sum(len(r["surname"])==2 for r in rows),
            "manifest_sha256":sha_path(path),"roster_sha256":sha_path(WRITERS),
            "name_text_policy":"SHA256(text)[0] % 8 == 0 for validation; all training names use the complement.",
            "inputs":"Only val roster IDs, val DGRL writer IDs, pinned output vocabulary, and those validation members in official Train ZIPs."}
    save_json(OUT/"val_names_receipt.json",report)
    print(json.dumps(report,ensure_ascii=False))


if __name__=="__main__":
    main()
