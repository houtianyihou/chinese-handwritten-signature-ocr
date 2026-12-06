"""Build writer-matched signature, real training-text substring, and balanced glyph domains."""
import argparse
from bisect import bisect
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import accumulate
import json
from multiprocessing import get_context
from pathlib import Path
import unicodedata

from sig_v2_glyphs import (OUT, VERSIONS, WRITERS, VOCAB_PATH, Glyphs, combine, index_records, load_roster,
                           names_for_writer, quotas, rng_for, save_json, sha_path, vocab, write_rows)

STATE={}
DOMAINS=("train_signatures","train_phrases","train_chars")
# Signature and glyph risks are stratified by version. The supplementary 1.2
# repertoire rarely contains neighbors in natural Chinese prose. Its phrase
# contribution is smaller; every one of its training writers still contributes.
VERSION_COUNTS={"train_signatures":(49500,27000,13500),"train_phrases":(44000,32000,4000),
                "train_chars":(33000,18000,9000)}


def is_han(c):
    return "\u4e00"<=c<="\u9fff"


def has_latin(text):
    return any(c.isascii() and c.isalpha() for c in text)


def make_phrase_pool(lines, allowed, version):
    """Every entry is a real contiguous span, preserving original punctuation and case."""
    rng=rng_for("phrases",version)
    unique={}
    for rowid,(_,line) in enumerate(lines):
        start=None
        for i,c in enumerate(line+"\ufffd"):
            if c in allowed and c!="\ufffd" and not c.isspace():
                if start is None:
                    start=i
            elif start is not None:
                n=i-start
                if n>=2:
                    for _ in range(min(14,max(4,n))):
                        length=rng.randint(2,min(n,10))
                        at=rng.randint(start,i-length)
                        phrase=line[at:at+length]
                        if any(ch.isalnum() for ch in phrase):
                            unique.setdefault(phrase,(rowid,at))
                    # Retain rare code-switches and numeral/symbol contexts even
                    # when random windows in a long training line miss that token.
                    for at in range(start,i):
                        interesting = (line[at].isascii() and line[at].isalnum()
                                       or unicodedata.category(line[at]).startswith("P"))
                        if interesting:
                            left=max(start,min(at-rng.randrange(3),i-2))
                            ln=rng.randint(2,min(10,i-left))
                            phrase=line[left:left+ln]
                            if any(ch.isalnum() for ch in phrase):
                                unique.setdefault(phrase,(rowid,left))
                start=None
    groups=defaultdict(list)
    for text,(rowid,offset) in unique.items():
        sample=(text,rowid,offset)
        groups["any"].append(sample)
        if any(is_han(c) for c in text):
            groups["han"].append(sample)
        if any(c.isdigit() for c in text):
            groups["digit"].append(sample)
        if has_latin(text):
            groups["latin"].append(sample)
        if any(unicodedata.category(c).startswith("P") for c in text):
            groups["punct"].append(sample)
    if not groups["any"]:
        raise ValueError(f"no training spans for HWDB{version}")
    return groups


def build_plans(writers,lines):
    dictionary=vocab()
    observed=defaultdict(list)
    by_version=defaultdict(list)
    for w,info in writers.items():
        version=info["version"]
        by_version[version].append(w)
        for ch in index_records(info,dictionary):
            observed[version,ch].append(w)
    mandatory=defaultdict(list)
    chars_by_version=defaultdict(set)
    for (version,ch),authors in sorted(observed.items()):
        mandatory[rng_for("cover",version,ch).choice(authors)].append(ch)
        chars_by_version[version].add(ch)
    plans=defaultdict(dict)
    for j,ver in enumerate(VERSIONS):
        authors=sorted(by_version[ver],key=lambda w:rng_for("writer_quota",w).random())
        for d in DOMAINS:
            for w,n in quotas(authors,VERSION_COUNTS[d][j]).items():
                plans[w][d]=n
    freq=Counter(c for _,line in lines for c in line if c in dictionary)
    pools={v:make_phrase_pool(lines,cs,v) for v,cs in chars_by_version.items()}
    print("Train substrings by version / content predicates:",
          {v:{k:len(x) for k,x in g.items()} for v,g in pools.items()},flush=True)
    return {"writers":writers,"plans":dict(plans),"mandatory":dict(mandatory),"freq":freq,"pools":pools,
            "lines":lines,"chars_by_version":chars_by_version,"dictionary":dictionary}


def phrases_for_writer(keys,n,version,rng):
    samples=STATE["pools"][version]
    result=[]; seen=set()
    for i in range(n):
        draw=rng.random()
        kind="latin" if draw<.075 else "digit" if draw<.20 else "punct" if draw<.38 else "han"
        for attempt in range(3000):
            candidates=samples.get(kind) if attempt<200 else samples["any"]
            text,rowid,at=rng.choice(candidates or samples["any"])
            if text in seen or not all(c in keys for c in text):
                continue
            path,line=STATE["lines"][rowid]
            if line[at:at+len(text)]!=text:
                raise ValueError("phrase and source training line disagree")
            seen.add(text)
            result.append((text,{"text_source_image":path,"text_start":at}))
            break
        else:
            raise ValueError(f"could not source {n} distinct real spans for {version}")
    return result


def balanced_chars(keys,n,mandatory,rng):
    chars=sorted(keys)
    weights=list(accumulate((STATE["freq"].get(ch,0)+1)**.4 for ch in chars))
    lengths=[1 if i%3==0 else 2+rng.randrange(5) for i in range(n)]
    rng.shuffle(lengths)
    slots=[[(None) for _ in range(length)] for length in lengths]
    positions=[(i,j) for i,row in enumerate(slots) for j in range(len(row))]
    # Prefer singles for the coverage guarantee; the rest of the stream is
    # tempered using frequencies from the independent, training-only corpus.
    rng.shuffle(positions)
    positions.sort(key=lambda ij:len(slots[ij[0]])!=1)
    if len(mandatory)>len(positions):
        raise ValueError("insufficient coverage slots")
    for char,(i,j) in zip(mandatory,positions):
        if char not in keys:
            raise ValueError("coverage assigned to absent source glyph")
        slots[i][j]=char
    return [("".join(ch if ch is not None else chars[bisect(weights,rng.random()*weights[-1])]
                     for ch in row),{}) for row in slots]


def generate_writer(w):
    info=STATE["writers"][w]
    records=index_records(info,STATE["dictionary"])
    raw=Glyphs(info,records)
    for domain in DOMAINS:
        rng=rng_for(20261201,domain,w)
        n=STATE["plans"][w][domain]
        if domain=="train_signatures":
            specs=names_for_writer(records,n,rng,False)
        elif domain=="train_phrases":
            specs=phrases_for_writer(records,n,info["version"],rng)
        else:
            specs=balanced_chars(records,n,STATE["mandatory"].get(w,[]),rng)
        write_rows(OUT,info,domain,specs,raw,rng)
    # Release the decoded glyphs of previous writers in long-lived worker processes.
    raw.crop.cache_clear()
    return w


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=8)
    args=ap.parse_args()
    writers,lines=load_roster("train")
    global STATE
    STATE=build_plans(writers,lines)
    with ProcessPoolExecutor(args.workers,mp_context=get_context("fork")) as pool:
        for i,w in enumerate(pool.map(generate_writer,writers,chunksize=1),1):
            if i%75==0 or i==len(writers):
                print(f"Rendered {i}/{len(writers)} writers",flush=True)
    summary={}
    for domain in DOMAINS:
        path=combine(OUT,domain,writers)
        sizes=Counter();versions=Counter();chars=Counter();authors=set()
        compact=bridge=compound=digit=latin=punct=han=0
        with path.open() as fp:
            for line in fp:
                r=json.loads(line); t=r["text"]
                authors.add(r["writer"]); sizes[len(t)]+=1; versions[r["version"]]+=1; chars.update(t)
                compact+=any(g<0 for g in r["gaps"]); bridge+=r["bridges"]>0
                compound+=len(r.get("surname",""))==2
                digit+=any(c.isdigit() for c in t); latin+=has_latin(t)
                punct+=any(unicodedata.category(c).startswith("P") for c in t)
                han+=any(is_han(c) for c in t)
        if set(authors)!=set(writers) or list(versions[v] for v in VERSIONS)!=list(VERSION_COUNTS[domain]):
            raise ValueError(f"unmet version/writer coverage in {domain}")
        if domain=="train_chars":
            required=set.union(*STATE["chars_by_version"].values())
            if set(chars)!=required:
                raise ValueError("observed GNT train alphabet not fully covered")
        summary[domain]={"rows":sum(sizes.values()),"writers":len(authors),"versions":dict(versions),"lengths":dict(sizes),
                         "classes":len(chars),"han_classes":sum(is_han(c) for c in chars),
                         "non_han_classes":sum(not is_han(c) for c in chars),"rows_with_negative_gap":compact,
                         "rows_with_bridges":bridge,"compound_surnames":compound,"rows_with_digit":digit,
                         "rows_with_latin":latin,"rows_with_punctuation":punct,"rows_with_han":han,
                         "sha256":sha_path(path)}
    summary["inputs"]={"writers_sha256":sha_path(WRITERS),"train_lines_sha256":sha_path("data/processed/train.jsonl"),
                       "vocab_sha256":sha_path(VOCAB_PATH),"phrase_corpus_rows":len(lines),
                       "gnt_official_archives":sorted({v["source_archive"] for v in writers.values()}),
                       "train_character_weight":"Version rows 55:30:15; within writer (HWDB2 training count + 1)^0.4 after observed-class guarantee.",
                       "signature_text_partition":"Training excludes the predeclared validation-name SHA256 residue. No validation names or references are read."}
    save_json(OUT/"train_receipt.json",summary)
    (OUT/"TRAIN_READY").write_text("complete\n")
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
