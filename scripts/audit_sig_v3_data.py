"""Verify every V3 development row against author split, source-record bytes and PNG content."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
import struct
import zipfile

from PIL import Image
from sig_v2_glyphs import ARCHIVES,WRITERS,load_roster,sha_path,save_json,vocab
from sig_v3_names import ART,DATA,gb1,han

DOMAINS=("train_signatures","train_phrases","train_chars_and_shorts","val_names")
H=struct.Struct("<I2sHH")
STATE={}
def check_writer(w):
    info=STATE["roster"][w];role=info["split"];version=info["version"]
    if role not in ("train","val") or "TrainPart" not in info["source_archive"]:raise ValueError("Invalid author")
    with zipfile.ZipFile(ARCHIVES/info["source_archive"]) as z:blob=z.read(info["source_member"])
    records={};supported=set();raw_han=set();offset=0
    while offset<len(blob):
        size,t,width,height=H.unpack_from(blob,offset)
        assert size==10+width*height and offset+size<=len(blob)
        try:c=t.rstrip(b"\x00").decode("gbk")
        except UnicodeDecodeError:c=""
        if width and height:
            if han(c) and len(c)==1:raw_han.add(c)
            if c in STATE["vocab"]:records[offset]=c;supported.add(c)
        offset+=size
    assert offset==len(blob)
    names=set();solo=set();stats={};direct={}
    for domain in (DOMAINS[:3] if role=="train" else DOMAINS[-1:]):
        if domain=="train_phrases":lines=STATE["phrase_rows"][w]
        else:lines=(DATA/"shards"/domain/(w+".jsonl")).read_text().splitlines()
        counts=Counter();paths=set();styles=Counter();branches=Counter();lengths=Counter()
        for line in lines:
            r=json.loads(line);text=r["text"];p=Path(r["image"])
            assert p.parent==DATA/"images"/domain/version/w and p not in paths and len(text)==len(r["offsets"])
            paths.add(p)
            assert (r["writer"],r["version"],r["split"],r["source_archive"],r["source_member"])==(w,version,role,info["source_archive"],info["source_member"])
            assert "".join(records[o] for o in r["offsets"])==text
            with Image.open(p) as im:
                assert im.format=="PNG" and im.mode=="L" and im.size==(r["width"],r["height"]) and r["height"]==48
                im.load()
                assert im.getextrema()[0]<245
            counts["pngs"]+=1;counts["gnt_offsets"]+=len(text);lengths[len(text)]+=1
            if domain=="train_phrases":
                assert 2<=len(text)<=10 and STATE["texts"][r["text_source_image"]][r["text_start"]:r["text_start"]+len(text)]==text
                counts["verified_phrases"]+=1
                continue
            s=r["layout"];styles[s]+=1
            assert len(r["gaps"])==len(text)-1 and len(r["glyph_x_scale"])==len(text)
            lo,hi={"wide":(8,20),"compact":(-5,-1),"normal":(0,10),"plain":(1,5)}[s]
            assert all(lo<=x<=hi for x in r["gaps"])
            scales=r["glyph_x_scale"]
            assert all(1.15<=x<=1.45 for x in scales) if s=="wide" else all(x==1. for x in scales)
            if domain=="train_chars_and_shorts":
                assert 1<=len(text)<=4
                if len(text)==1:solo.add(text)
                continue
            branch=r["first_source"];branches[branch]+=1
            if r["kind"]=="wide_single":
                assert role=="train" and len(text)==1 and s=="wide"
                continue
            surname=r["surname"]
            assert 2<=len(text)<=4 and text.startswith(surname) and len(text)-len(surname) in (1,2)
            assert all(c in STATE["given"] for c in text[len(surname):])
            if branch=="uniform_hwdb10_gb1":assert len(surname)==1 and surname in STATE["strict"]
            elif branch=="compound":assert surname in STATE["compound"]
            else:assert branch=="surname_or_transliteration" and surname in STATE["single"]
            assert (sha256(("sig-v3-name|"+text).encode()).digest()[0]%8==0)==(role=="val")
            names.add(text)
        stats[domain]={"counts":counts,"styles":styles,"branches":branches,"lengths":lengths}
    return w,version,role,supported,raw_han,solo,names,stats


def main():
    train,lines=load_roster("train");val,_=load_roster("val")
    all_roles=json.loads(WRITERS.read_text())
    test={w for w,q in all_roles.items() if q["split"]=="test"}
    assert len(train)==734 and len(val)==82 and len(test)==204 and not (set(train)&set(val) or set(train)&test or set(val)&test)
    d=json.loads((ART/"data/name_repertoires.json").read_text())
    phrase_rows=defaultdict(list)
    with (DATA/"train_phrases.jsonl").open() as f:
        for line in f:phrase_rows[json.loads(line)["writer"]].append(line)
    STATE.update(roster={**train,**val},texts=dict(lines),vocab=vocab(),phrase_rows=phrase_rows,single=set(d["single"]),compound=set(d["compound"]),
                 given=set(d["given"]),strict=set(d["strict_open"]))
    dev={r:set() for r in ("train","val")};src=defaultdict(set);raw=defaultdict(set);solo=defaultdict(set)
    totals={k:{a:Counter() for a in ("counts","styles","branches","lengths","versions")} for k in DOMAINS}
    with ProcessPoolExecutor(10,mp_context=get_context("fork")) as pool:
        for w,v,role,cs,rawchars,singles,names,stats in pool.map(check_writer,[*train,*val],chunksize=1):
            if role=="train":src[v].update(cs);raw[v].update(rawchars);solo[v].update(singles)
            dev[role].update(names)
            for domain,m in stats.items():
                for k,counts in m.items():totals[domain][k].update(counts)
                totals[domain]["versions"][v]+=m["counts"]["pngs"]
    assert not dev["train"]&dev["val"]
    assert all(solo[v]==src[v] for v in src)
    assert {c for c in src["1.0"]&gb1()}==set(d["strict_open"])
    assert set(d["given"])=={c for c in src["1.0"]|src["1.1"] if han(c)}
    assert len(d["single"])>=500
    sigs,phr,chars,names=(totals[k] for k in DOMAINS)
    assert [m["counts"]["pngs"] for m in (sigs,phr,chars,names)]==[90000,80000,168000,800]
    assert sigs["styles"]==dict(compact=18000,normal=45000,wide=27000)
    assert names["styles"]==dict(compact=160,normal=400,wide=240)
    assert sigs["branches"]["uniform_hwdb10_gb1"]==17640 and names["branches"]["uniform_hwdb10_gb1"]==160
    assert sigs["branches"]["single_control"]==1800
    assert chars["versions"]=={"1.0":84000,"1.1":50400,"1.2":33600}
    assert chars["lengths"]=={1:84000,2:28000,3:28000,4:28000}
    hashes={}
    for k in DOMAINS:
        path=DATA/(k+".jsonl");h=sha256()
        if k!="train_phrases":
            for w in sorted(val if k=="val_names" else train):
                h.update((DATA/"shards"/k/(w+".jsonl")).read_bytes())
            assert h.hexdigest()==sha_path(path)
        hashes[k]=sha_path(path)
    doc={"source_sha256":hashes,"domains":totals,"all_pngs":sum(x["counts"]["pngs"] for x in totals.values()),
         "all_gnt_byte_offsets":sum(x["counts"]["gnt_offsets"] for x in totals.values()),"train_val_name_text_overlap":0,
         "train_writers":len(train),"val_writers":len(val),"official_gnt_test_writer_ids_only":len(test),"cross_split_writer_overlap":0,
         "test_labels_images_or_archives_read":[],"train_gnt_character_classes":{v:len(s) for v,s in src.items()},"covered_as_independent_singletons":{v:len(s) for v,s in solo.items()},
         "raw_train_han_classes":{v:len(s) for v,s in raw.items()},"raw_train_gb1_intersection":{v:len(s&gb1()) for v,s in raw.items()},
         "source_gb1_absent_from_model_vocab":sorted((raw["1.1"]&gb1())-STATE["vocab"]),
         "gb1_missing_in_all_training_11_glyphs":sorted(gb1()-raw["1.1"]),
         "hwdb10_extra_outside_gb1":len(raw["1.0"]-gb1()),"uniform_first_support":len(STATE["strict"]),
         "name_characters":len(STATE["given"]),"disjoint_full_name_strings":{role:len(group) for role,group in dev.items()},
         "priors_sha256":sha_path(ART/"priors_from_train.json")}
    save_json(ART/"data/data_audit.json",doc);(DATA/"AUDIT_READY").write_text("complete\n")
    print(json.dumps(doc,ensure_ascii=False),flush=True)


if __name__=="__main__":main()
