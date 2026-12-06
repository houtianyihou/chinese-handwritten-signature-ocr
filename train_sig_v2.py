"""Reproducible BF16 online signature adaptation, four-domain EMA selection, and causal joint training."""
import argparse
import copy
import hashlib
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from rapidfuzz.distance import Levenshtein
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import PPOCRV5MobileRecForTextRecognition

from infer import decode, image_groups
from sig_model_v2 import CausalScorer, SignatureTransformerRecognizer, load_sig_checkpoint
from sig_preprocess import prepare_image_v2
from train import load_jsonl, write_json


NAMES=("lines","signatures","phrases","chars")
COUNTS=(16,12,8,4)
TRAIN=(Path("data/processed/train.jsonl"), *[Path(f"data/sig_v2/train_{s}.jsonl") for s in NAMES[1:]])
VALID={"lines":Path("data/processed/val.jsonl"),"short":Path("data/hwdb1/processed/val.jsonl"),
       "single":Path("data/hwdb1/processed/val_single.jsonl"),"names":Path("data/sig_v2/val_names.jsonl")}
STAGE_DIR={3:"stage3_e2e_transformer",4:"stage4_hybrid_attn"}
SEED=2027
STEPS=500
EMA=0.999
PRETRAINED=Path("data/pretrained/ppocrv5")
OUT=Path("artifacts/sig_v2")


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def save_torch(path,obj):
    tmp=path.with_suffix(".part")
    torch.save(obj,tmp)
    tmp.replace(path)


def augment(arr,rng):
    im=Image.fromarray(arr)
    # Extra canvas keeps slanted foreground inside the image.
    if rng.random()<0.65:
        tangent=math.tan(math.radians(rng.uniform(-14,14)))
        margin=math.ceil(48*abs(tangent))
        im=im.transform((im.width+2*margin,48),Image.Transform.AFFINE,
                        (1,-tangent,-margin+tangent*24,0,1,0),
                        resample=Image.Resampling.BILINEAR,fillcolor=255)
    if rng.random()<0.55:
        # Bound vertical displacement on wide body-text lines, preserving the full ±4° range on signatures.
        limit=min(4.0,math.degrees(math.atan(20/max(im.width,1))))
        im=im.rotate(rng.uniform(-limit,limit),Image.Resampling.BILINEAR,expand=True,fillcolor=255)
    scale=rng.uniform(.85,1.20)
    width=min(3200,max(8,round(im.width*48/im.height*scale)))
    im=im.resize((width,48),Image.Resampling.BILINEAR)
    if rng.random()<.30:
        filt=ImageFilter.MinFilter(3) if rng.random()<.55 else ImageFilter.MaxFilter(3)
        im=Image.blend(im,im.filter(filt),rng.uniform(.15,.55))
    gray=np.array(im,dtype=np.float32)
    if rng.random()<.55:
        gray=255-(255-gray)*rng.uniform(.62,1.0)
    if rng.random()<.50:
        gradient=np.linspace(-.5,.5,width,dtype=np.float32)[None,:]*rng.uniform(-14,14)
        gradient=gradient+np.linspace(-.5,.5,48,dtype=np.float32)[:,None]*rng.uniform(-12,12)
        gray+=gradient-rng.uniform(0,7)
    if rng.random()<.35:
        gray+=rng.normal(0,rng.uniform(.4,2.8),gray.shape).astype(np.float32)
    return gray.clip(0,255).astype(np.uint8)


class TrainImages(Dataset):
    def __init__(self,paths,chars):
        vocab={v:i for i,v in enumerate(chars) if i}
        self.domains=[]
        self.stats={}
        for name,path in zip(NAMES,paths,strict=True):
            rows=load_jsonl(path)
            eligible=[(r["image"],[vocab[c] for c in r["text"]]) for r in rows if r["text"] and
                      len(r["text"])<512 and all(c in vocab for c in r["text"])]
            if not eligible:
                raise ValueError(f"Empty training domain {name}")
            self.domains.append(eligible)
            self.stats[name]={"manifest_rows":len(rows),"eligible_rows":len(eligible),
                              "excluded_rows":len(rows)-len(eligible),"manifest_sha256":checksum(path)}

    def __len__(self):
        return sum(map(len,self.domains))

    def __getitem__(self,key):
        domain,idx,seed=key
        path,label=self.domains[domain][idx]
        with Image.open(path) as im:
            arr=prepare_image_v2(im)
        arr=augment(arr,np.random.default_rng(seed))
        # CTC also needs an intervening blank between consecutive repeated labels.
        min_steps=len(label)+sum(a==b for a,b in zip(label,label[1:]))
        if (math.ceil(arr.shape[1]/8)+2)<min_steps:
            width=min(3200,max(arr.shape[1],min_steps*8))
            arr=np.asarray(Image.fromarray(arr).resize((width,48),Image.Resampling.BILINEAR))
        return arr,label,domain


class DomainBatches:
    """No repeats in a domain until its current shuffled pool has been exhausted."""
    def __init__(self,domains,steps):
        self.sizes=list(map(len,domains))
        self.steps=steps
        self.epoch=0
        # Move a minimal first-seen coverage set to the front of the shuffled
        # character stream, so the fixed budget exposes every available class.
        first=np.random.default_rng(SEED+30000).permutation(self.sizes[3])
        seen=set()
        cover=[]
        remaining=[]
        for idx in first:
            labels=domains[3][idx][1]
            if any(c not in seen for c in labels):
                cover.append(idx)
                seen.update(labels)
            else:
                remaining.append(idx)
        self.char_first=np.asarray(cover+remaining,dtype=np.int64)
        self.coverage_prefix={"rows":len(cover),"classes":len(seen)}

    def __len__(self):
        return self.steps

    def __iter__(self):
        vectors=[]
        for domain,(size,quota) in enumerate(zip(self.sizes,COUNTS,strict=True)):
            count=self.steps*quota
            start=self.epoch*count
            parts=[]
            while sum(map(len,parts))<count:
                cur=start+sum(map(len,parts))
                cycle,offset=divmod(cur,size)
                perm=(self.char_first if domain==3 and cycle==0 else
                      np.random.default_rng(SEED+domain*10000+cycle).permutation(size))
                end=min(size,offset+count-sum(map(len,parts)))
                parts.append(perm[offset:end])
            vectors.append(np.concatenate(parts))
        rng=np.random.default_rng(SEED+100000+self.epoch)
        for step in range(self.steps):
            items=[]
            for dom,quota in enumerate(COUNTS):
                for idx in vectors[dom][step*quota:(step+1)*quota]:
                    items.append((dom,int(idx),int(rng.integers(2**32))))
            yield items


def collate_train(items):
    # Variable-size microbatches retain a single four-domain optimizer update.
    groups=defaultdict(list)
    for arr,label,domain in items:
        width=next(w for w in (320,512,768,1024,1536,2048,3200) if w>=arr.shape[1])
        groups[width].append((arr,label,domain))
    output=[]
    for width,rows in groups.items():
        # Limit large CTC and CE working tensors when a rare long line is sampled.
        chunk_size=max(1,min(len(rows),4096//(width//8)))
        for start in range(0,len(rows),chunk_size):
            group=rows[start:start+chunk_size]
            pixels=np.full((len(group),48,width),127.5,dtype=np.float32)
            lengths=[]
            for j,(arr,_,_) in enumerate(group):
                pixels[j,:,:arr.shape[1]]=arr
                lengths.append(min(width//8,math.ceil(arr.shape[1]/8)+2))
            data=torch.from_numpy(pixels).div_(127.5).sub_(1).unsqueeze(1)
            output.append((data,lengths,[r[1] for r in group],[r[2] for r in group]))
    return output


class ValidationImages(Dataset):
    def __init__(self,rows):
        self.rows=rows
    def __len__(self):
        return len(self.rows)
    def __getitem__(self,idx):
        with Image.open(self.rows[idx]["image"]) as im:
            return prepare_image_v2(im)


def as_list(items):
    return items


def make_validation(paths,workers):
    result={}
    for name,path in paths.items():
        rows=load_jsonl(path)
        loader=DataLoader(ValidationImages(rows),batch_size=128,num_workers=workers,collate_fn=as_list)
        images=[arr for items in loader for arr in items]
        result[name]=(rows,images)
    return result


def set_trainable(model,stage,epoch):
    model.requires_grad_(False)
    model.train()
    adapters=[model.up_proj,model.blocks,model.final_norm,model.down_proj]
    late_stages=list(model.base.model.backbone.encoder.blocks[-2:])+[model.base.head.encoder]
    groups={"visual":late_stages,"transformer":adapters,"head":[model.base.head.head]}
    active={"transformer"} if stage==3 and epoch<=2 else set(groups)
    if stage==4:
        groups["decoder"]=[model.decoder]
        active={"decoder"} if epoch<=3 else set(groups)
    for name,modules in groups.items():
        for module in modules:
            module.requires_grad_(name in active)
            module.train(name in active)
    # Keep running normalization statistics fixed, including the unfused stem and SVTR convolutions.
    for module in model.modules():
        if isinstance(module,nn.modules.batchnorm._BatchNorm):
            module.eval()
    return groups,active


def initialize_optimizer(groups):
    options=[]
    for key,modules in groups.items():
        params=[p for module in modules for p in module.parameters()]
        options.append({"params":params,"name":key,"weight_decay":0.0 if key=="head" else .01})
    return torch.optim.AdamW(options,lr=1e-4,fused=True)


def schedule(optimizer,stage,epoch,i,steps):
    if stage==3 and epoch<=2:
        rates={"transformer":5e-4}
    elif stage==4 and epoch<=3:
        rates={"decoder":5e-4}
    else:
        warm,total=(2,14) if stage==3 else (3,7)
        t=((epoch-warm-1)*steps+i)/max(1,(total-warm)*steps-1)
        cosine=.5*(1+math.cos(math.pi*t))
        initial=({"visual":8e-5,"transformer":3e-4,"head":1.5e-4} if stage==3 else
                 {"visual":2e-5,"transformer":5e-5,"head":2e-5,"decoder":2e-4})
        rates={k:v*cosine for k,v in initial.items()}
    for grp in optimizer.param_groups:
        grp["lr"]=rates.get(grp["name"],0.0)


def exact_ctc(logits,lengths,labels):
    # Merge absent symbols into a single unused class while retaining their exact full-vocabulary mass.
    ids=sorted({0}.union(*labels))
    lookup={symbol:k for k,symbol in enumerate(ids)}
    target=torch.tensor([lookup[c] for a in labels for c in a],device=logits.device)
    ids=torch.tensor(ids,device=logits.device)
    fp=logits.float()
    keep=torch.zeros(fp.shape[-1],device=fp.device,dtype=torch.bool)
    keep[ids]=True
    others=fp.masked_fill(keep,-torch.inf).logsumexp(-1,keepdim=True)
    compact=torch.cat((fp.index_select(-1,ids),others),dim=-1)
    logp=F.log_softmax(compact.float(),dim=-1).transpose(0,1)
    return F.ctc_loss(logp,target,lengths,[len(y) for y in labels],blank=0,zero_infinity=True)


def epoch_train(model,ema,loader,optimizer,stage,epoch,steps,anchor):
    groups,active=set_trainable(model,stage,epoch)
    names=dict(model.named_parameters())
    ema_params=dict(ema.named_parameters())
    changed=[name for name,p in names.items() if p.requires_grad]
    src=[names[name].detach() for name in changed]
    dest=[ema_params[name] for name in changed]
    logged_ctc=logged_ce=0.
    observed=Counter()
    started=time.monotonic()
    for i,micros in enumerate(loader):
        schedule(optimizer,stage,epoch,i,steps)
        optimizer.zero_grad(set_to_none=True)
        for pixels,lengths,labels,domains in micros:
            n=len(labels)
            pixels=pixels.cuda(non_blocking=True).expand(-1,3,-1,-1).contiguous(memory_format=torch.channels_last)
            lens=torch.tensor(lengths,device="cuda")
            with torch.amp.autocast("cuda",dtype=torch.bfloat16):
                features,memory=model.encode_pixels(pixels,lens)
                logits=model.ctc_head(features)
                if stage==4:
                    inp,ref=model.teacher_ids(labels,lens.device)
                    attn=model.attention_logits(memory,lens,inp)
            ctc=exact_ctc(logits,lengths,labels)
            if stage==4:
                ce=F.cross_entropy(attn.float().flatten(0,1),ref.flatten(),ignore_index=-100,
                                   label_smoothing=.1,reduction="none").reshape_as(ref)
                ce=(ce.sum(1)/ref.ne(-100).sum(1)).mean()
                loss=.7*ctc+.3*ce
                logged_ce+=float(ce.detach())*n
            else:
                loss=ctc
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at {epoch}/{i}")
            (loss*(n/40)).backward()
            logged_ctc+=float(ctc.detach())*n
            observed.update(domains)
        if "head" in active:
            w,b=anchor
            head=model.base.head.head
            anchor_loss=1e-3*((head.weight-w).square().mean()+(head.bias-b).square().mean())
            anchor_loss.backward()
        torch.nn.utils.clip_grad_norm_([names[k] for k in changed],2.,error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(dest,src,1-EMA)
        if i==9 or (i+1)%100==0:
            print(f"S{stage} E{epoch} {i+1}/{steps} CTC={logged_ctc/((i+1)*40):.4f} CE={logged_ce/((i+1)*40):.4f} {time.monotonic()-started:.1f}s",flush=True)
    if list(observed[k] for k in range(4)) != [count*steps for count in COUNTS]:
        raise RuntimeError("Unexpected training domain counts")
    return {"train_ctc":logged_ctc/(steps*40),"train_attention_ce":logged_ce/(steps*40) if stage==4 else None,
            "observed_rows":{name:observed[k] for k,name in enumerate(NAMES)},
            "active_parameters":sum(names[k].numel() for k in changed),"train_seconds":time.monotonic()-started,
            "last_step_learning_rates":{g["name"]:g["lr"] for g in optimizer.param_groups}}


@torch.inference_mode()
def validate(ema,valid,chars,stage):
    ema.eval()
    lookup={c:i for i,c in enumerate(chars) if i}
    metrics={}
    for domain,(rows,images) in valid.items():
        edits=exact=ref_count=0
        att_nll=0.
        att_tokens=0
        for indices,pixels,lengths in image_groups(images,batch_size=32):
            lengths_t=torch.tensor(lengths,device="cuda")
            with torch.amp.autocast("cuda",dtype=torch.bfloat16):
                h,memory=ema.encode_pixels(pixels.cuda().contiguous(memory_format=torch.channels_last),lengths_t)
                logits=ema.ctc_head(h)
                if stage==4 and domain=="names":
                    labels=[[lookup[c] for c in rows[j]["text"]] for j in indices]
                    inp,ref=ema.teacher_ids(labels,lengths_t.device)
                    attention=ema.attention_logits(memory,lengths_t,inp)
            if stage==4 and domain=="names":
                att_nll+=float(F.cross_entropy(attention.float().flatten(0,1),ref.flatten(),
                                               ignore_index=-100,reduction="sum"))
                att_tokens+=int(ref.ne(-100).sum())
            texts=decode(logits.argmax(-1).cpu().tolist(),lengths,chars)
            for j,answer in zip(indices,texts,strict=True):
                truth=rows[j]["text"]
                edits+=Levenshtein.distance(answer,truth)
                ref_count+=len(truth)
                exact+=(answer==truth)
        metrics[domain]={"rows":len(rows),"chars":ref_count,"edits":edits,"exact":exact,
                         "cer":edits/ref_count,"exact_rate":exact/len(rows)}
        if att_tokens:
            metrics[domain]["attention_teacher_nll_per_token"]=att_nll/att_tokens
    loss=(metrics["lines"]["cer"]+metrics["short"]["cer"]+
          (1-metrics["single"]["exact_rate"])+(1-metrics["names"]["exact_rate"]))/4
    return metrics,loss


def save_model(path,model,chars,epoch,metric):
    save_torch(path,{"arch_version":model.arch_version,"config":model.base.config.to_dict(),"state":model.state_dict(),
                     "characters":chars,"epoch":epoch,"ema_decay":EMA,"val_composite_error":metric})


def run_stage(stage,args,dataset,valid,chars,anchor,paths):
    out=OUT/STAGE_DIR[stage]
    out.mkdir(parents=True,exist_ok=True)
    lock=out/"selection.json"
    if lock.exists():
        sel=json.loads(lock.read_text())
        if checksum(out/"model.pt")!=sel["checkpoint_sha256"]:
            raise ValueError("Locked model checksum mismatch")
        print(f"Stage {stage} already locked",flush=True)
        return
    total=14 if stage==3 else 7
    init_hash=checksum(PRETRAINED/"model.safetensors") if stage==3 else checksum(OUT/STAGE_DIR[3]/"model.pt")
    batch_sampler=DomainBatches(dataset.domains,args.steps)
    protocol={"character_first_cycle_coverage_prefix":batch_sampler.coverage_prefix,"stage":stage,"epochs":total,"steps_per_epoch":args.steps,"batch":40,"domain_counts_per_update":dict(zip(NAMES,COUNTS)),
              "seed":SEED,"selection":"Full four-domain greedy CTC: arithmetic mean of line CER, short CER, 1-single exact, 1-name exact. Stage 4 ties resolved by full validation-name teacher-forced NLL, then earliest epoch.",
              "ema_decay":EMA,"precision":"float32 parameters, CUDA BF16 forward autocast, FP32 normalized CTC and CE",
              "init_sha256":init_hash,"training_manifests":dataset.stats,
              "validation_manifests":{k:{"path":str(p),"sha256":checksum(p),"rows":len(valid[k][0])} for k,p in paths.items()},
              "code":{k:checksum(Path(__file__).with_name(k)) for k in ("train_sig_v2.py","sig_model_v2.py","sig_preprocess.py")}}
    proto=out/"protocol.json"
    if proto.exists() and protocol!=json.loads(proto.read_text()):
        raise RuntimeError("Output directory contains a different protocol")
    write_json(proto,protocol)
    torch.manual_seed(SEED+stage)
    if stage==3:
        base=PPOCRV5MobileRecForTextRecognition.from_pretrained(PRETRAINED,local_files_only=True)
        model=SignatureTransformerRecognizer(base).cuda()
    else:
        bundle=torch.load(OUT/STAGE_DIR[3]/"model.pt",map_location="cpu",weights_only=True)
        model,oldchars,_=load_sig_checkpoint(bundle,"cpu")
        assert oldchars==chars
        model.decoder=CausalScorer(len(chars))
        model.arch_version="sig_v2_stage4"
        model.cuda()
        del bundle
    model.base.model.to(memory_format=torch.channels_last)
    if any(p.dtype!=torch.float32 for p in model.parameters()):
        raise TypeError("Trainable model parameters must all be float32")
    ema=copy.deepcopy(model).requires_grad_(False).eval()
    groups,_=set_trainable(model,stage,1)
    optimizer=initialize_optimizer(groups)
    loader=DataLoader(dataset,batch_sampler=batch_sampler,num_workers=args.workers,
                      collate_fn=collate_train,persistent_workers=True,prefetch_factor=2,pin_memory=True)
    history=[]
    resume=out/"resume.pt"
    if resume.exists():
        s=torch.load(resume,weights_only=True,map_location="cpu")
        if s["protocol_sha256"]!=checksum(proto): raise RuntimeError("Resume protocol differs")
        model.load_state_dict(s["model"]); ema.load_state_dict(s["ema"]); optimizer.load_state_dict(s["optimizer"])
        torch.set_rng_state(s["rng"]);torch.cuda.set_rng_state(s["cuda_rng"])
        history=s["history"];del s
    best=min(((r["score"],r["attention_nll_tiebreak"],r["epoch"]) for r in history),default=(float("inf"),float("inf"),0))
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(len(history)+1,total+1):
        start=time.monotonic()
        batch_sampler.epoch=epoch-1+(14 if stage==4 else 0)
        r=epoch_train(model,ema,loader,optimizer,stage,epoch,args.steps,anchor)
        val_start=time.monotonic()
        metrics,score_val=validate(ema,valid,chars,stage)
        tie=metrics["names"].get("attention_teacher_nll_per_token",0.0)
        r.update({"epoch":epoch,"validation":metrics,"score":score_val,"attention_nll_tiebreak":tie,
                  "validation_seconds":time.monotonic()-val_start,"elapsed_seconds":time.monotonic()-start})
        print(json.dumps({"stage":stage,"epoch":epoch,"score":score_val,"metrics":metrics,
                          "elapsed_seconds":r["elapsed_seconds"]},ensure_ascii=False),flush=True)
        if (score_val,tie,epoch)<best:
            best=(score_val,tie,epoch)
            save_model(out/"model.pt",ema,chars,epoch,score_val)
        history.append(r)
        write_json(out/"history.json",history)
        save_torch(resume,{"model":model.state_dict(),"ema":ema.state_dict(),"optimizer":optimizer.state_dict(),
                          "rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state(),"history":history,
                          "protocol_sha256":checksum(proto)})
    selected=history[best[2]-1]
    info={"stage":stage,"arch_version":model.arch_version,"checkpoint_sha256":checksum(out/"model.pt"),
          "completed_epochs":len(history),"selected_epoch":best[2],"selection_score":best[0],
          "selected_validation":selected["validation"],"protocol_sha256":checksum(proto),
          "optimizer_updates":len(history)*args.steps,"domain_exposures":{k:len(history)*args.steps*n for k,n in zip(NAMES,COUNTS)},
          "model_parameters":sum(p.numel() for p in model.parameters()),
          "decoder_parameters":sum(p.numel() for p in model.decoder.parameters()) if stage==4 else 0,
          "peak_gpu_allocated_bytes":torch.cuda.max_memory_allocated(),"peak_gpu_reserved_bytes":torch.cuda.max_memory_reserved(),
          "train_seconds":sum(r["train_seconds"] for r in history),"validation_seconds":sum(r["validation_seconds"] for r in history),
          "epoch_total_seconds":sum(r["elapsed_seconds"] for r in history),"device":torch.cuda.get_device_name(),
          "torch":str(torch.__version__),"cuda":torch.version.cuda,"bf16_supported":torch.cuda.is_bf16_supported()}
    write_json(lock,info)
    print("LOCKED",json.dumps(info,ensure_ascii=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=["3","4","both"],default="both")
    p.add_argument("--steps",type=int,default=STEPS)
    p.add_argument("--workers",type=int,default=6)
    args=p.parse_args()
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The formal run requires a CUDA BF16 capable GPU")
    torch.set_num_threads(2);torch.set_float32_matmul_precision("high")
    random.seed(SEED);np.random.seed(SEED)
    chars=json.loads((PRETRAINED/"preprocessor_config.json").read_text())["character_list"]
    dataset=TrainImages(TRAIN,chars)
    valid=make_validation(VALID,args.workers)
    upstream=PPOCRV5MobileRecForTextRecognition.from_pretrained(PRETRAINED,local_files_only=True)
    head=upstream.head.head
    anchor=(head.weight.detach().clone().cuda(),head.bias.detach().clone().cuda())
    del upstream,head
    for stage in ((3,4) if args.stage=="both" else (int(args.stage),)):
        run_stage(stage,args,dataset,valid,chars,anchor,VALID)
        torch.cuda.empty_cache()


if __name__=="__main__":
    main()
