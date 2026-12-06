"""Shared writer isolation, label provenance and grayscale rendering for signature synthesis."""
import hashlib
import json
import random
import zipfile
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from build_name_probe import SURNAMES, GIVEN

OUT = Path("data/sig_v2")
WRITERS = Path("data/hwdb1/processed/writers.json")
INDEX = Path("data/hwdb1/processed/by_writer")
ARCHIVES = Path("data/hwdb1/raw")
VOCAB_PATH = Path("data/pretrained/ppocrv5/preprocessor_config.json")
VERSIONS = ("1.0", "1.1", "1.2")
# General surname and given-name knowledge, chosen independently of evaluation examples.
EXTRA_SURNAMES = set("褚滕巫费岑荀臧阚郜郗郅郏邰邴庾闵蔺郦仝荆晁翟郤蹇逯郇厍隗芮郝郁甄靳骆嵇詹裴茅翦谌戚缪逄奚仉赖欧沈傅顾邱侯谭梁孔彭钱郑谢")
EXTRA_GIVEN = set("瑶晓婷凯思丽雅琴梦梓涵昕琳琪琦琛玥曦昊晟瑜钰玮祺璇璐煜昱骁潇熙珂璟颖萱桐旻韬睿芮骏霖芷妍姝婧琬珊珺骅歆泽玟昀隽祎皓晗宸骐玺晖蓉祯淼茜筱烨瑾珏宓越雯茵")
COMPOUND_SURNAMES = "欧阳 司马 上官 诸葛 夏侯 皇甫 令狐 司徒 慕容 司空 东方 尉迟 公孙 长孙 宇文".split()
COMMON = set("王李张刘陈杨黄赵吴周徐孙马朱胡郭何林高罗郑梁谢宋唐许韩冯邓曹彭曾肖田董潘袁于蒋蔡余杜叶程苏魏吕丁任沈姚卢姜崔钟谭陆汪范金石廖贾夏韦傅方白邹孟熊秦邱江尹薛闫段雷侯龙史陶黎贺顾毛郝龚邵万钱严赖覃洪武莫孔向常")


def sha_path(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def rng_for(*keys):
    token = "|".join(map(str, keys)).encode()
    return random.Random(int.from_bytes(hashlib.sha256(token).digest()[:8], "big"))


def vocab():
    return {c for c in json.loads(VOCAB_PATH.read_text())["character_list"] if len(c) == 1 and c != "\ufffd"}


def load_roster(split):
    if split not in {"train","val"}:
        raise ValueError("Only development writers can contribute to synthesis")
    full = json.loads(WRITERS.read_text())
    role_ids = {s:{w for w,r in full.items() if r["split"]==s} for s in ("train","val","test")}
    if [len(role_ids[s]) for s in ("train","val","test")] != [734,82,204]:
        raise ValueError("unexpected GNT split")
    if any(role_ids[a]&role_ids[b] for a,b in (("train","val"),("train","test"),("val","test"))):
        raise ValueError("writer overlap")
    # Read only the matching development manifest, never a test manifest or a test ZIP.
    matches = {}
    lines = []
    manifest = Path(f"data/processed/{split}.jsonl")
    with manifest.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            w = str(row["writer"])
            if matches.setdefault(w, row["version"]) != row["version"]:
                raise ValueError("DGRL writer ID changes version")
            if split=="train":
                lines.append((row["image"],row["text"]))
    if set(matches) != role_ids[split]:
        raise ValueError("GNT and DGRL partitions disagree")
    chosen = {}
    for w in sorted(role_ids[split]):
        info = dict(full[w], writer=w)
        if ("TrainPart" not in info["source_archive"] or matches[w][2:] != info["version"][2:]
                or Path(info["source_member"]).name.split("-")[0]!=w):
            raise ValueError(f"forbidden or ambiguous source for writer {w}")
        chosen[w] = info
    return chosen, lines


def index_records(info, dictionary):
    p=INDEX/info["version"]/info["writer"]/"records.npy"
    records=np.load(p,allow_pickle=False)
    by_label=defaultdict(list)
    for r in records:
        c=chr(r["codepoint"])
        if c in dictionary and r["width"] and r["height"]:
            by_label[c].append((int(r["offset"]),int(r["width"]),int(r["height"])))
    return dict(by_label)


def quotas(writers, n):
    q,r=divmod(n,len(writers))
    return {w:q+int(i<r) for i,w in enumerate(writers)}


@lru_cache(maxsize=131072)
def val_text(text):
    return hashlib.sha256(text.encode("utf-8")).digest()[0] % 8 == 0


def names_for_writer(keys, count, rng, is_val):
    keys=set(keys)
    primary=sorted(keys & (SURNAMES | COMMON))
    secondary=sorted(keys & EXTRA_SURNAMES)
    given=sorted(keys & (GIVEN | EXTRA_GIVEN))
    preferred=sorted(keys & COMMON)
    compound=[s for s in COMPOUND_SURNAMES if set(s)<=keys]
    if not (primary or secondary) or not given:
        raise ValueError("no admissible Chinese name components for writer")
    rows=[]; seen=set()
    for _ in range(count):
        for attempt in range(2000):
            if compound and rng.random()<.07:
                surname=rng.choice(compound)
                n=2 if rng.random()<.8 else 1
            else:
                if preferred and rng.random()<.68:
                    surname=rng.choice(preferred)
                elif primary and (not secondary or rng.random()<.88):
                    surname=rng.choice(primary)
                else:
                    surname=rng.choice(secondary or primary)
                n=1 if rng.random()<.36 else 2
            chars=rng.choices(given,k=n)
            text=surname+"".join(chars)
            if text in seen or val_text(text)!=is_val:
                continue
            seen.add(text); rows.append((text,{"surname":surname}))
            break
        else:
            raise ValueError("insufficient unique name combinations")
    return rows


class Glyphs:
    def __init__(self,info,records):
        self.records=records
        with zipfile.ZipFile(ARCHIVES/info["source_archive"]) as z:
            self.data=z.read(info["source_member"])

    @lru_cache(maxsize=4096)
    def crop(self,offset,w,h):
        image=Image.frombytes("L",(w,h),self.data[offset+10:offset+10+w*h])
        bounds=image.point([255 if x<243 else 0 for x in range(256)]).getbbox()
        return image.crop(bounds) if bounds else image

    def original(self,char,rng):
        offset,w,h=rng.choice(self.records[char])
        return self.crop(offset,w,h),offset


def attachment_point(patch, right):
    yy,xx=np.where(patch<205)
    if not len(xx):
        return None
    # Offline bitmaps have no stroke order. Use an outer-band ink pixel, near mid-height.
    edge=np.max(xx) if right else np.min(xx)
    keep=(xx>=edge-max(1,patch.shape[1]//8)) if right else (xx<=edge+max(1,patch.shape[1]//8))
    xs,ys=xx[keep],yy[keep]
    distance=np.abs(ys-.55*patch.shape[0]) + .30*np.abs(xs-edge)
    i=int(np.argmin(distance))
    return int(xs[i]),int(ys[i])


def render(text,glyphs,rng,signature):
    compact=signature and rng.random()<.40
    gaps=[rng.randint(-8,-1) if compact else rng.randint(0,8) if signature else rng.randint(1,5)
          for _ in range(len(text)-1)]
    tilt=rng.randint(-4,4) if signature else rng.randint(-1,1)
    cursor=7; patches=[]; offsets=[]
    for i,char in enumerate(text):
        glyph,offset=glyphs.original(char,rng)
        target=rng.randint(36,45) if signature and i==0 else rng.randint(28,42) if signature else rng.randint(34,41)
        scale=min(target/glyph.height,54/glyph.width)
        w,h=max(1,round(glyph.width*scale)),max(1,round(glyph.height*scale))
        patch=np.asarray(glyph.resize((w,h),Image.Resampling.LANCZOS))
        baseline=44+round(tilt*(i/max(1,len(text)-1)-.5))
        y=max(1,min(47-h,baseline-h))
        patches.append((cursor,y,patch)); offsets.append(offset)
        if i<len(gaps):
            cursor+=max(2,w+gaps[i])
    width=max(x+im.shape[1] for x,_,im in patches)+7
    canvas=np.full((48,width),255,dtype=np.uint8)
    for x,y,patch in patches:
        rect=canvas[y:y+patch.shape[0],x:x+patch.shape[1]]
        np.minimum(rect,patch,out=rect)
    bridges=0
    if signature and len(text)>1 and rng.random()<.35:
        mask=Image.new("L",(3*width,3*48),255)
        draw=ImageDraw.Draw(mask)
        # Most writers connect only a subset of their adjacent characters.
        edges=rng.sample(range(len(text)-1),rng.randint(1,len(text)-1))
        for i in edges:
            x,y,a=patches[i]; nx,ny,b=patches[i+1]
            left=attachment_point(a,True); right=attachment_point(b,False)
            if left is None or right is None: continue
            x0,y0=x+left[0],y+left[1]; x1,y1=nx+right[0],ny+right[1]
            mx,my=(x0+x1)/2,(y0+y1)/2+rng.uniform(-3.5,3.5)
            points=[]
            for u in np.linspace(0,1,13):
                v=1-u
                points.append((round(3*(v*v*x0+2*v*u*mx+u*u*x1)),round(3*(v*v*y0+2*v*u*my+u*u*y1))))
            draw.line(points,fill=rng.randint(90,170),width=3*rng.randint(1,2))
            bridges+=1
        overlay=np.asarray(mask.resize((width,48),Image.Resampling.LANCZOS))
        np.minimum(canvas,overlay,out=canvas)
    return Image.fromarray(canvas),offsets,{"gaps":gaps,"baseline_delta":tilt,"bridges":bridges}


def write_rows(out, info, subset, specs, glyphs, rng):
    image_dir=out/"images"/subset/info["version"]/info["writer"]
    image_dir.mkdir(parents=True,exist_ok=True)
    shard=out/"shards"/subset/(info["writer"]+".jsonl")
    shard.parent.mkdir(parents=True,exist_ok=True)
    part=shard.with_suffix(".part")
    with part.open("w",encoding="utf-8") as fp:
        for i,(text,source) in enumerate(specs):
            image,offsets,layout=render(text,glyphs,rng,subset in {"train_signatures","val_names"})
            path=image_dir/f"{i:04d}.png"
            image.save(path,compress_level=1)
            row={"image":str(path),"text":text,"writer":info["writer"],"version":info["version"],
                 "width":image.width,"height":48,"split":info["split"],"source_archive":info["source_archive"],
                 "source_member":info["source_member"],"offsets":offsets,**source,**layout}
            fp.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")
    part.replace(shard)
    return shard


def combine(out, key, writers):
    import shutil
    target=out/(key+".jsonl")
    part=target.with_suffix(".part")
    with part.open("wb") as fp:
        for w in sorted(writers):
            with (out/"shards"/key/(w+".jsonl")).open("rb") as source:
                shutil.copyfileobj(source,fp)
    part.replace(target)
    return target


def save_json(path, obj):
    tmp=Path(path).with_suffix(".part")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    tmp.replace(path)
