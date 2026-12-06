"""Cross-check every synthetic label against its original GNT bytes and the training corpus."""
import hashlib
import json
import struct
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from PIL import Image

from sig_v2_glyphs import ARCHIVES, OUT, WRITERS, VOCAB_PATH, sha_path, save_json

KEYS=("train_signatures","train_phrases","train_chars","val_names")
RAW_INDEX=struct.Struct("<I2sHH")
DATA_ARTIFACT=Path("artifacts/sig_v2/stage2_data")
TRAIN_TEXT={}
ROSTER={}
EXPECTED={}
DICTIONARY=set()


def is_han(c):
    return "\u4e00"<=c<="\u9fff"


def check_writer(writer):
    info=ROSTER[writer]
    role=info["split"]
    if role not in {"train","val"} or "TrainPart" not in info["source_archive"]:
        raise AssertionError(f"forbidden source: {writer}")
    with zipfile.ZipFile(ARCHIVES/info["source_archive"]) as z:
        blob=z.read(info["source_member"])
    classes=set(); names=set(); expected_classes=set()
    if role=="train":
        # Independently recover the entire train alphabet from source records.
        at=0
        while at<len(blob):
            size,tag,w,h=RAW_INDEX.unpack_from(blob,at)
            assert size==10+w*h and at+size<=len(blob)
            try:
                c=tag.rstrip(b"\0").decode("gbk")
            except UnicodeDecodeError:
                c=""
            if w and h and c in DICTIONARY:
                expected_classes.add(c)
            at+=size
        assert at==len(blob)
    result={}
    for kind in KEYS if role=="train" else ("val_names",):
        if role=="train" and kind=="val_names":
            continue
        verified=refs=0
        paths=set()
        sample_length=Counter()
        with (OUT/"shards"/kind/(writer+".jsonl")).open() as stream:
            for line in stream:
                row=json.loads(line)
                path=Path(row["image"])
                assert path.parent==OUT/"images"/kind/info["version"]/writer
                assert str(path) not in paths
                paths.add(str(path))
                assert (row["writer"],row["version"],row["split"],row["source_archive"],row["source_member"])==(
                    writer,info["version"],role,info["source_archive"],info["source_member"])
                labels=[]
                for offset in row["offsets"]:
                    size,tag,w,h=RAW_INDEX.unpack_from(blob,offset)
                    assert 0<w and 0<h and size==10+w*h and offset+size<=len(blob)
                    labels.append(tag.rstrip(b"\0").decode("gbk"))
                text=row["text"]
                assert "".join(labels)==text and all(c in DICTIONARY for c in text)
                with Image.open(path) as im:
                    assert im.mode=="L" and im.size==(row["width"],48) and row["height"]==48
                    im.verify()
                assert len(row["gaps"])==len(text)-1
                if kind in ("train_signatures","val_names"):
                    assert 2<=len(text)<=4 and text.startswith(row["surname"])
                    assert 1<=len(text)-len(row["surname"])<=2 and all(-8<=x<=8 for x in row["gaps"])
                    assert (hashlib.sha256(text.encode()).digest()[0]%8==0)==(kind=="val_names")
                    names.add(text)
                elif kind=="train_phrases":
                    assert 2<=len(text)<=10
                    origin=TRAIN_TEXT[row["text_source_image"]]
                    i=row["text_start"]
                    assert origin[i:i+len(text)]==text
                else:
                    assert 1<=len(text)<=6
                    classes.update(text)
                verified+=1;refs+=len(labels);sample_length[len(labels)]+=1
        result[kind]={"pngs":verified,"verified_gnt_byte_offsets":refs,"lengths":sample_length}
    return writer,role,result,classes,expected_classes,names


def main():
    global TRAIN_TEXT,ROSTER,DICTIONARY
    ROSTER=json.loads(WRITERS.read_text())
    DICTIONARY={c for c in json.loads(VOCAB_PATH.read_text())["character_list"] if len(c)==1 and c!="\ufffd"}
    ids={s:{w for w,r in ROSTER.items() if r["split"]==s} for s in ("train","val","test")}
    assert not(ids["train"] & ids["val"] or ids["train"] & ids["test"] or ids["val"] & ids["test"])
    assert [len(ids[s]) for s in ("train","val","test")]==[734,82,204]
    for split in ("train","val"):
        actual=set()
        with Path(f"data/processed/{split}.jsonl").open() as fp:
            for line in fp:
                r=json.loads(line)
                actual.add(r["writer"])
                if split=="train":
                    TRAIN_TEXT[r["image"]]=r["text"]
        assert actual==ids[split]
    authors={d:set() for d in KEYS}
    by_set={d:Counter() for d in KEYS}
    by_length={d:Counter() for d in KEYS}
    actual_classes=set();expected_classes=set()
    train_names=set();val_names=set()
    with ProcessPoolExecutor(8,mp_context=get_context("fork")) as pool:
        for w,role,counts,chars,alphabet,names in pool.map(check_writer,sorted(ids["train"]|ids["val"])):
            actual_classes.update(chars);expected_classes.update(alphabet)
            (train_names if role=="train" else val_names).update(names)
            for d,metrics in counts.items():
                authors[d].add(w)
                by_set[d].update({k:v for k,v in metrics.items() if k!="lengths"})
                by_length[d].update(metrics["lengths"])
    assert not train_names & val_names
    assert actual_classes==expected_classes
    hashes={}
    for d in KEYS:
        assert authors[d]==ids["val" if d=="val_names" else "train"]
        h=hashlib.sha256()
        for w in sorted(authors[d]):
            h.update((OUT/"shards"/d/(w+".jsonl")).read_bytes())
        assert h.hexdigest()==sha_path(OUT/(d+".jsonl"))
        hashes[d]=h.hexdigest()
    audit={"per_domain":{k:{**v,"lengths":dict(by_length[k]),"writers":len(authors[k]),
                            "manifest_sha256":hashes[k]} for k,v in by_set.items()},
           "total_verified_png":sum(v["pngs"] for v in by_set.values()),
           "total_verified_gnt_byte_offsets":sum(v["verified_gnt_byte_offsets"] for v in by_set.values()),
           "train_val_writer_overlap":0,"training_vs_test_writer_overlap":0,
           "gnt_writer_roster":{"train":734,"val":82,"test_ids_only":204,"gnt_only_test_id":"371"},
           "test_label_or_image_inputs":[],
           "distinct_train_signature_texts":len(train_names),"distinct_validation_name_texts":len(val_names),
           "exact_signature_text_overlap_train_vs_val":0,"verified_train_phrase_source_spans":by_set["train_phrases"]["pngs"],
           "observed_train_vocabulary_han":sum(is_han(c) for c in expected_classes),
           "observed_train_vocabulary_non_han":sum(not is_han(c) for c in expected_classes),
           "observed_train_classes_missing_from_chars":0}
    DATA_ARTIFACT.mkdir(parents=True,exist_ok=True)
    save_json(DATA_ARTIFACT/"data_audit.json",audit)
    print(json.dumps(audit,ensure_ascii=False))


if __name__=="__main__":
    main()
