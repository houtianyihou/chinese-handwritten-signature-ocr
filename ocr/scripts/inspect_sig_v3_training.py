"""Training- and validation-only diagnostics after the synthetic data has been generated."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

from sig_v2_glyphs import sha_path,save_json
from sig_v3_names import ART,DATA

OUT=ART/"data"
DIAGNOSTIC_CHARS="卓阿鹏莎布"
def summarize(path):
    first=Counter();given=Counter();tokens=Counter();valid_examples=0
    for line in path.open():
        row=json.loads(line)
        if row.get("kind","name")!="name":continue
        t=row["text"];n=row["surname"];assert t.startswith(n)
        first[t[0]]+=1;given.update(t[len(n):]);tokens.update(t);valid_examples+=1
    return {"rows":valid_examples,"manifest_sha256":sha_path(path),"distinct_first_chars":len(first),"distinct_given_chars":len(given),
            "distinct_name_chars":len(tokens),"prompt_examples":{c:{"first":first[c],"given":given[c],"anywhere":tokens[c]} for c in DIAGNOSTIC_CHARS}}


def rendering_examples():
    classes=("正常字距姓名","紧凑连笔姓名","宽体姓名","宽体单字对照","随机短串","真实语料片段")
    selected={}
    for domain in ("train_signatures","train_chars_and_shorts","train_phrases"):
        with (DATA/(domain+".jsonl")).open() as f:
            for line in f:
                r=json.loads(line);t=r["text"]
                if domain=="train_signatures":
                    if r["kind"]=="wide_single":k=classes[3]
                    elif r["layout"]=="normal" and len(t)==3:k=classes[0]
                    elif r["layout"]=="compact" and r["bridges"] and len(t)==3:k=classes[1]
                    elif r["layout"]=="wide" and len(t)==3:k=classes[2]
                    else:continue
                elif domain=="train_chars_and_shorts":
                    if len(t)!=3:continue
                    k=classes[4]
                else:
                    if not(4<=len(t)<=8 and any(c.isdigit() or c.isascii() and c.isalpha() for c in t)):continue
                    k=classes[5]
                key=sha256(("v3-training-panel|"+r["image"]).encode()).digest()
                if k not in selected or key<selected[k][0]:selected[k]=(key,r)
    fonts=[Path(p) for p in ("/mnt/c/Windows/Fonts/msyh.ttc","/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc","/System/Library/Fonts/Hiragino Sans GB.ttc")]
    font=next(p for p in fonts if p.is_file());title=ImageFont.truetype(str(font),27);body=ImageFont.truetype(str(font),23)
    page=Image.new("RGB",(1200,438),"#ffffff");draw=ImageDraw.Draw(page);receipt=[]
    for i,caption in enumerate(classes):
        _,r=selected[caption];dx=(i%3)*400;dy=(i//3)*219
        draw.text((dx+200,dy+24),caption,font=title,fill="#174e50",anchor="mm")
        with Image.open(r["image"]) as im:
            scale=min(360/im.width,92/im.height)
            patch=im.convert("RGB").resize((round(im.width*scale),round(im.height*scale)),Image.Resampling.LANCZOS)
        page.paste(patch,(dx+(400-patch.width)//2,dy+56+(97-patch.height)//2))
        draw.text((dx+200,dy+176),r["text"],font=body,fill="#194550",anchor="mm")
        if i%3:draw.line((dx,dy+12,dx,dy+196),fill="#cad7d7",width=2)
        if i>=3:draw.line((dx+14,dy,dx+384,dy),fill="#cad7d7",width=2)
        receipt.append(dict(panel=caption,**{k:r[k] for k in ("image","text","writer","version","offsets")}))
    page.save(OUT/"training_examples.png");save_json(OUT/"training_examples.json",receipt)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows={};priors={}
    for v in ("v2","v3"):
        train=summarize(Path(f"data/sig_{v}/train_signatures.jsonl"));val=summarize(Path(f"data/sig_{v}/val_names.jsonl"))
        prior=json.loads(Path(f"artifacts/sig_{v}/priors_from_train.json").read_text())
        priors[v]=prior
        rows[v]=dict(train=train,val=val,prior={"first_chars":len(set(prior["common_surnames"])),"given_chars":len(set(prior["common_given"])),
          "surname_log_bonus":prior["surname_log_bonus"],"given_log_bonus":prior["given_log_bonus"],
          "prompt_examples":{c:{"first_bonus_eligible":c in prior["common_surnames"],"given_bonus_eligible":c in prior["common_given"]} for c in DIAGNOSTIC_CHARS}})
    identical=("vocabulary_size","counted_tokens","source_sha256","floor_logp","unigram","bigram","unseen_transition_log_ratio")
    if not all(priors["v2"][k]==priors["v3"][k] for k in identical):
        raise ValueError("General language priors differed")
    save_json(OUT/"name_coverage_comparison.json",{
        "scope":"Development data after V3 name generation. The five characters are the user-supplied historical illustrations and do not construct the lexicon or the data.",
        "general_language_prior_agreement":{"identical_fields":list(identical),"source_tokens":priors["v3"]["counted_tokens"],
             "nonblank_output_classes":priors["v3"]["vocabulary_size"],
             "v2_sha256":sha_path("artifacts/sig_v2/priors_from_train.json"),"v3_sha256":sha_path(ART/"priors_from_train.json")},**rows})
    rendering_examples()


if __name__=="__main__":main()
