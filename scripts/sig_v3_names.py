"""Training-only repertoires, open Chinese names, and their offline source priors."""
from collections import Counter, defaultdict
from itertools import accumulate
import json
import math
from pathlib import Path

import numpy as np

from sig_v2_glyphs import INDEX, WRITERS, VERSIONS, VOCAB_PATH, rng_for, save_json, sha_path, vocab

DATA=Path("data/sig_v3")
ART=Path("artifacts/sig_v3")
LEX=Path("configs/sig_v3/open_name_lexicon.json")
SEED=20261202


def han(c):
    return "\u4e00"<=c<="\u9fff"


def gb1():
    result=set()
    for lead in range(0xB0,0xD8):
        for trail in range(0xA1,0xFF):
            try:
                result.add(bytes((lead,trail)).decode("gb2312"))
            except UnicodeDecodeError:
                pass
    assert len(result)==3755
    return result


def inventory(roster):
    valid=vocab()
    sets={v:set() for v in VERSIONS}
    authors=defaultdict(list)
    for w,meta in sorted(roster.items()):
        v=meta["version"]
        records=np.load(INDEX/v/w/"records.npy",allow_pickle=False)
        active=records[(records["width"]>0)&(records["height"]>0)]
        labels={chr(int(n)) for n in np.unique(active["codepoint"])}&valid
        sets[v].update(labels)
        for c in labels:
            authors[v,c].append(w)
    return sets,authors


def dictionaries(sets):
    lex=json.loads(LEX.read_text())
    g=gb1()
    han_sets={v:{c for c in s if han(c)} for v,s in sets.items()}
    all_seen=set.union(*han_sets.values())
    surnames=set(lex["classic_surnames"])
    singles=({x for x in surnames if len(x)==1}|set(lex["unihan_surname_readings"])|set(lex["transliteration_initials"]))&all_seen
    compounds=sorted(x for x in surnames if len(x)>1 and set(x)<=all_seen)
    if len(singles)<500:raise ValueError("Fewer than 500 distinct surname/transliteration initials")
    broad=han_sets["1.0"]|han_sets["1.1"]
    strict=g&han_sets["1.0"]
    return {"single":sorted(singles),"compound":compounds,"given":sorted(broad),"strict_open":sorted(strict),
            "gb1":sorted(g),"hwdb10":sorted(han_sets["1.0"]),"hwdb11":sorted(han_sets["1.1"]),
            "gb1_missing_from_hwdb10":sorted(g-han_sets["1.0"]),
            "hwdb10_beyond_gb1":sorted(han_sets["1.0"]-g),"lexicon_sha256":sha_path(LEX)}


def write_priors(texts,d):
    classes=json.loads(VOCAB_PATH.read_text())["character_list"]
    if classes[0]!="blank":
        raise ValueError("Unexpected PP-OCRv5 CTC blank index")
    seq=classes[1:]
    valid=set(seq)
    counts=Counter();contexts=Counter();pairs=Counter()
    for _,s in texts:
        counts.update(c for c in s if c in valid)
        for x,y in zip(s,s[1:]):
            if x in valid and y in valid:
                contexts[x]+=1;pairs[x,y]+=1
    Z=sum(counts.values())+0.5*len(seq)
    uni={c:math.log((n+.5)/Z) for c,n in counts.items()}
    bigram={}
    for (x,y),n in sorted(pairs.items()):
        pu=math.exp(uni[y]);prob=.70*pu+.30*(n+4*pu)/(contexts[x]+4)
        bigram.setdefault(x,{})[y]=round(math.log(prob),7)
    path=ART/"priors_from_train.json"
    source=Path("data/processed/train.jsonl")
    doc={"source":str(source),"source_sha256":sha_path(source),"vocabulary_size":len(seq),
         "train_lines":len(texts),"train_writers":734,"counted_tokens":sum(counts.values()),
         "unigram_smoothing":.5,"bigram_mixture":[.70,.30],"bigram_backoff_pseudocount":4,
         "floor_logp":math.log(.5/Z),"unigram":uni,"bigram":bigram,"unseen_transition_log_ratio":
         {x:math.log(.70+.30*4/(n+4)) for x,n in contexts.items()},
         "common_surnames":"".join(sorted(set(d["single"])|{n[0] for n in d["compound"]})),
         "common_given":"".join(d["given"]),"surname_log_bonus":.35,"given_log_bonus":.15,
         "unlisted_name_bonus":0.,"name_sources":str(LEX),"name_sources_sha256":sha_path(LEX)}
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(doc,ensure_ascii=False,separators=(",",":"))+"\n");tmp.replace(path)
    return counts


def per_writer_names(records,d,frequency):
    own=set(records)
    strict=sorted(own&set(d["strict_open"]))
    given=sorted(own&set(d["given"]))
    regular=sorted(own&set(d["single"]))
    compound=[c for c in d["compound"] if set(c)<=own]
    originals=sorted(own&set(d["hwdb10"]))
    h11=sorted(own&set(d["hwdb11"]))
    cum=list(accumulate((frequency[c]+1)**.35 for c in h11))
    if not given or not regular:raise ValueError("Writer has no eligible surname or given glyph")
    def draw_given(rnd):
        if originals and (not h11 or rnd.random()<.6):
            return rnd.choice(originals)
        if h11:return rnd.choices(h11,cum_weights=cum,k=1)[0]
        return rnd.choice(given)
    return strict,regular,compound,draw_given
