"""Make the V3 four manifests from development authors only. Run from the PC project root."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
import shutil

from sig_v2_glyphs import Glyphs, VERSIONS, combine, index_records, load_roster, quotas, rng_for, save_json, sha_path, vocab
from sig_v3_names import ART,DATA,LEX,SEED,dictionaries,han,inventory,per_writer_names,write_priors
from sig_v3_render import render_word

TRAIN_SIG="train_signatures"
VAL_SIG="val_names"
CHARS="train_chars_and_shorts"
PHRASES="train_phrases"
S={}


def validation_text(s):
    return sha256(("sig-v3-name|"+s).encode()).digest()[0]%8==0


def writer_slots(roster,counts):
    result=[]
    for v,n in zip(VERSIONS,counts):
        writers=sorted((w for w,meta in roster.items() if meta["version"]==v),key=lambda w:rng_for(SEED,"author_quota",w).random())
        for w,q in quotas(writers,n).items():
            if q<1:raise ValueError("Missing writer")
            result.extend([w]*q)
    return result


def name_plan(roster,split,eligible):
    is_val=split=="val"
    count=800 if is_val else 90000
    n12=sum(info["version"]=="1.2" for info in roster.values())
    counts=(round((count-n12)*.56),count-n12-round((count-n12)*.56),n12) if is_val else (49500,38700,1800)
    slots=writer_slots(roster,counts)
    rng=rng_for(SEED,"name_plan",split);rng.shuffle(slots)
    controls=0 if is_val else 1800
    layout=["compact"]*(count//5)+["normal"]*(count//2)+["wide"]*(count*3//10-controls)+["wide_single"]*controls
    rng.shuffle(layout)
    possible=[i for i,(w,style) in enumerate(zip(slots,layout)) if w in eligible and style!="wide_single"]
    opens=set(rng.sample(possible,(count-controls)//5))
    plan=defaultdict(list)
    for i,(w,style) in enumerate(zip(slots,layout)):
        plan[w].append((style,i in opens))
    return plan


def char_plan(roster,all_authors):
    by_writer=defaultdict(list)
    required=defaultdict(list)
    for (v,c),authors in sorted(all_authors.items()):
        w=rng_for(SEED,"single_class",v,c).choice(authors)
        required[w].append(c)
    for v,total in zip(VERSIONS,(84000,50400,33600)):
        ws=sorted(w for w,r in roster.items() if r["version"]==v)
        q=quotas(ws,total)
        slots=[w for w in ws for _ in range(q[w]-len(required[w]))]
        lens=[1]*(total//2-sum(len(required[w]) for w in ws))
        for k in (2,3,4):lens.extend([k]*(total//6))
        rng_for(SEED,v,"lengths").shuffle(lens)
        for w,k in zip(slots,lens,strict=True):by_writer[w].append((k,None))
        for w in ws:
            by_writer[w].extend((1,c) for c in required[w])
            rng_for(SEED,v,w,"char_order").shuffle(by_writer[w])
    return by_writer


def names_for(info,records,specs,rng):
    strict,single,compound,draw_given=per_writer_names(records,S["d"],S["freq"])
    single_glyphs=sorted(c for c in records if han(c))
    validation=info["split"]=="val"
    seen=set()
    for label,open_first in specs:
        if label=="wide_single":
            yield rng.choice(single_glyphs),"wide",{"kind":"wide_single","first_source":"single_control","surname":""}
            continue
        if open_first:
            surname=rng.choice(strict);source="uniform_hwdb10_gb1"
        elif compound and rng.random()<.065:
            surname=rng.choice(compound);source="compound"
        else:
            surname=rng.choice(single);source="surname_or_transliteration"
        for _ in range(5000):
            k=1 if rng.random()<.4 else 2
            text=surname+"".join(draw_given(rng) for _ in range(k))
            if text not in seen and validation_text(text)==validation:
                break
        else:raise RuntimeError(f"No eligible name for writer {info['writer']}, prefix {surname}")
        seen.add(text)
        yield text,label,{"kind":"name","first_source":source,"surname":surname}


def glyph_sequences(records,specs,rng):
    keys=sorted(records)
    for length,required in specs:
        if required is not None:
            if required not in records or length!=1:raise ValueError("Invalid single-class assignment")
            text=required
        else:
            text="".join(rng.choices(keys,k=length))
        layout="wide" if length==1 and rng.random()<.30 else "plain"
        yield text,layout,{"kind":"single" if length==1 else "random_short","coverage_single":required is not None}


def render_manifest(info,domain,rows,glyphs,rng):
    w=info["writer"];v=info["version"]
    base=DATA/"images"/domain/v/w;base.mkdir(parents=True,exist_ok=True)
    path=DATA/"shards"/domain/(w+".jsonl");path.parent.mkdir(parents=True,exist_ok=True)
    partial=path.with_suffix(".part")
    with partial.open("w",encoding="utf-8") as f:
        for i,(txt,layout,details) in enumerate(rows):
            im,offsets,geometry=render_word(txt,glyphs,rng,layout);target=base/f"{i:04d}.png"
            im.save(target,compress_level=1)
            row={"image":str(target),"text":txt,"writer":w,"version":v,"split":info["split"],"width":im.width,"height":im.height,
                 "source_archive":info["source_archive"],"source_member":info["source_member"],"offsets":offsets,**details,**geometry}
            f.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")
    partial.replace(path)


def generate_writer(w):
    info=S["writers"][w]; records=index_records(info,S["vocab"]); glyphs=Glyphs(info,records)
    sd=VAL_SIG if info["split"]=="val" else TRAIN_SIG
    rng=rng_for(SEED,sd,w)
    render_manifest(info,sd,names_for(info,records,S["names"][w],rng),glyphs,rng)
    if sd==TRAIN_SIG:
        rng=rng_for(SEED,CHARS,w)
        render_manifest(info,CHARS,glyph_sequences(records,S["chars"][w],rng),glyphs,rng)
    glyphs.crop.cache_clear()
    return w


def materialize_phrases(train,lines):
    # The phrase domain is intentionally identical across V2/V3. Copy each image
    # into V3 (no hardlinks), validate its writer and actual training-source substring.
    source=Path("data/sig_v2/train_phrases.jsonl");truth=dict(lines)
    dest=DATA/(PHRASES+".jsonl");tmp=dest.with_suffix(".part")
    count=latin=digit=punct=0;authors=set()
    with source.open() as fp,tmp.open("w") as out:
        for line in fp:
            r=json.loads(line); w=r["writer"];txt=r["text"];i=r["text_start"]
            assert w in train and r["split"]=="train" and r["source_archive"]==train[w]["source_archive"]
            assert truth[r["text_source_image"]][i:i+len(txt)]==txt
            original=Path(r["image"]);rel=original.relative_to("data/sig_v2")
            if rel.parts[:2]!=("images",PHRASES):raise ValueError("Unexpected phrase storage")
            target=DATA/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(original,target)
            r["image"]=str(target);r["kind"]="training_corpus_substring"
            out.write(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n")
            authors.add(w);count+=1
    if authors!=set(train) or count!=80000:raise ValueError("Phrase coverage differs")
    tmp.replace(dest)
    return {"source_manifest":str(source),"source_sha256":sha_path(source),"rows":count,"writers":len(authors),"image_copy":"Independent bytes; identical V2 phrase examples held fixed."}


def describe(domain):
    path=DATA/(domain+".jsonl")
    versions=Counter();writers=set();lengths=Counter();styles=Counter();kinds=Counter();source=Counter()
    alphabet=set();singles=set();firsts=set();givens=set();gnt=0;names=set();signatures=0;by_ver=defaultdict(set)
    digits=latin=punct=0
    import unicodedata
    with path.open() as fp:
        for line in fp:
            r=json.loads(line);t=r["text"];w=r["writer"];v=r["version"]
            writers.add(w);versions[v]+=1;lengths[len(t)]+=1;alphabet.update(t);by_ver[v].update(t);gnt+=len(r["offsets"])
            styles[r.get("layout","plain")]+=1;kinds[r["kind"]]+=1;source[r.get("first_source","none")]+=1
            if len(t)==1:singles.add(t)
            if r["kind"]=="name":
                signatures+=1;names.add(t);firsts.add(t[0]);givens.update(t[len(r["surname"]):])
            digits+=any(c.isdigit() for c in t);latin+=any(c.isascii() and c.isalpha() for c in t)
            punct+=any(unicodedata.category(c).startswith("P") for c in t)
    return {"rows":sum(versions.values()),"writers":len(writers),"versions":dict(versions),"lengths":dict(lengths),"layouts":dict(styles),
            "kinds":dict(kinds),"first_source":dict(source),"name_rows":signatures,"distinct_names":len(names),"distinct_first_chars":len(firsts),
            "distinct_given_chars":len(givens),"single_classes":len(singles),"all_classes":len(alphabet),"han_classes":sum(han(c) for c in alphabet),
            "version_classes":{v:len(x) for v,x in by_ver.items()},"rows_with_digit":digits,"rows_with_latin":latin,"rows_with_punctuation":punct,
            "source_offsets":gnt,"manifest_sha256":sha_path(path)}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--workers",type=int,default=10);args=ap.parse_args()
    DATA.mkdir(parents=True,exist_ok=True);report_dir=ART/"data";report_dir.mkdir(parents=True,exist_ok=True)
    train,lines=load_roster("train");val,_=load_roster("val")
    observed,authors=inventory(train);d=dictionaries(observed);freq=write_priors(lines,d)
    save_json(report_dir/"name_repertoires.json",d)
    strict=set(d["strict_open"])
    eligible={w for (v,c),owners in authors.items() if c in strict for w in owners}
    _,vauth=inventory(val);v_eligible={w for (v,c),owners in vauth.items() if c in strict for w in owners}
    global S
    S={"vocab":vocab(),"d":d,"freq":freq,"writers":{**train,**val},"names":{**name_plan(train,"train",eligible),**name_plan(val,"val",v_eligible)},
       "chars":char_plan(train,authors)}
    with ProcessPoolExecutor(args.workers,mp_context=get_context("fork")) as pool:
        for _ in pool.map(generate_writer,sorted(val)):pass
        combine(DATA,VAL_SIG,val);vr=describe(VAL_SIG);save_json(report_dir/"val_names_receipt.json",vr)
        (DATA/"VAL_READY").write_text(vr["manifest_sha256"]+"\n")
        print("VAL_READY",vr,flush=True)
        jobs={w:pool.submit(generate_writer,w) for w in sorted(train)}
        fr=materialize_phrases(train,lines)
        for i,(w,job) in enumerate(jobs.items(),1):
            job.result()
            if i%100==0: print("Train writers",i,flush=True)
    combine(DATA,TRAIN_SIG,train);combine(DATA,CHARS,train)
    receipt={k:describe(k) for k in (TRAIN_SIG,PHRASES,CHARS)}
    receipt["phrase_reuse"]=fr;receipt["seed"]=SEED
    receipt["source_train_lines_sha256"]=sha_path("data/processed/train.jsonl")
    receipt["priors_sha256"]=sha_path(ART/"priors_from_train.json")
    save_json(report_dir/"train_receipt.json",receipt);(DATA/"TRAIN_READY").write_text("complete\n")
    print("TRAIN_READY",json.dumps(receipt,ensure_ascii=False),flush=True)


if __name__=="__main__":main()
