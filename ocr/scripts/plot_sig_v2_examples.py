"""Illustrate the new training domains with four reproducibly chosen training panels."""
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/sig_v2"
OUT=ROOT/"artifacts/sig_v2/stage2_data"


def example(dataset,filter_row):
    found=None
    for line in (DATA/(dataset+".jsonl")).open():
        r=json.loads(line)
        if not filter_row(r):
            continue
        key=hashlib.sha256(r["image"].encode()).digest()
        if found is None or key<found[0]:
            found=(key,r)
    if found is None:
        raise ValueError(dataset)
    return found[1]


def main():
    cases=[
        ("独立汉字",example("train_chars",lambda r:len(r["text"])==1 and "\u4e00"<=r["text"]<="\u9fff")),
        ("正常字距姓名",example("train_signatures",lambda r:len(r["text"])==3 and min(r["gaps"])>=2 and not r["bridges"])),
        ("负字距与游丝",example("train_signatures",lambda r:len(r["text"])==3 and min(r["gaps"])<=-3 and r["bridges"])),
        ("含符号的自然短语",example("train_phrases",lambda r:5<=len(r["text"])<=8 and any(c.isdigit() for c in r["text"]) and
                                            any("\u4e00"<=c<="\u9fff" for c in r["text"])))
    ]
    font=next(Path(p) for p in ("/mnt/c/Windows/Fonts/msyh.ttc","/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                                "/System/Library/Fonts/Hiragino Sans GB.ttc") if Path(p).is_file())
    title,body=[ImageFont.truetype(str(font),n) for n in (29,21)]
    paper=Image.new("RGB",(1240,260),"white")
    draw=ImageDraw.Draw(paper)
    receipt=[]
    for i,(caption,r) in enumerate(cases):
        x=i*310
        canvas=Image.new("RGB",(294,130),"white")
        with Image.open(ROOT/r["image"]) as im:
            w,h=im.size
            ratio=min(280/w,106/h)
            img=im.convert("RGB").resize((max(1,round(w*ratio)),max(1,round(h*ratio))),Image.Resampling.LANCZOS)
        canvas.paste(img,((294-img.width)//2,(130-img.height)//2))
        paper.paste(canvas,(x+8,65))
        draw.text((x+155,30),caption,font=title,anchor="mm",fill="#00685f")
        draw.text((x+155,218),r["text"],font=body,anchor="mm",fill="#182d2e")
        if i:
            draw.line((x,15,x,240),fill="#cbd9d6",width=2)
        receipt.append({"panel":caption,**{k:r[k] for k in ("image","text","writer","version","offsets")}})
    OUT.mkdir(parents=True,exist_ok=True)
    paper.save(OUT/"training_examples.png")
    (OUT/"training_examples.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n")

if __name__=="__main__":
    main()
