"""Compare singleton CTC against path enumeration; verify cut geometry, unit width mass and log scores."""
import itertools
import json
import math
import os
from pathlib import Path
import sys
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT/"artifacts/sig_v4/runtime/triton"))
from sig_progressive_v4 import boundaries,crop_graph,singleton_scores,normalize_crop


def exhaustive(logits, length):
    lp=logits.log_softmax(-1).cpu().numpy()
    by_class=[[] for _ in range(lp.shape[1])]
    for path in itertools.product(range(lp.shape[1]),repeat=length):
        collapsed=[k for i,k in enumerate(path) if k and (not i or k!=path[i-1])]
        if len(collapsed)==1:
            by_class[collapsed[0]].append(sum(lp[t,k] for t,k in enumerate(path)))
    return np.array([np.logaddexp.reduce(x) for x in by_class[1:]])


def main():
    im=Image.new("L",(144,48),255)
    pen=ImageDraw.Draw(im)
    for x in (10,55,102):
        pen.rectangle((x,7,x+26,39),outline=0,width=4)
        pen.line((x+12,8,x+12,38),fill=60,width=3)
    a=np.array(im)
    blank=np.log(np.array([.95,.1,.1,.15,.80,.99,.9,.1,.15,.2,.8,.99,.1,.2,.1,.3,.99,.99]))
    labels=np.array([0,1,1,1,0,0,0,2,2,2,0,0,3,3,3,3,0,0])
    l,w,c=boundaries(a,blank,labels)
    assert l==10 and w==119 and len(c)<=8
    assert all(b-a>=8 for a,b in itertools.pairwise(sorted(c)))
    edges=crop_graph(w,c)
    assert edges
    all_paths=[]
    def walk(x,path):
        if x==w:
            assert math.isclose(sum((b-a)/w for a,b in itertools.pairwise(path)),1.)
            all_paths.append(path)
        else:
            for b in edges[x]:
                assert 12<=b-x<=110
                walk(b,[*path,b])
    walk(0,[0])
    assert any(len(path)>=4 for path in all_paths)
    faint=np.where(a<250,232,255).astype(np.uint8)
    recovered=normalize_crop(faint[:,7:39])
    assert recovered.shape[0]==48 and recovered.min()<100
    torch.manual_seed(2026)
    scores=torch.randn(3,5,4)
    lengths=torch.tensor([2,4,5])
    ref=np.stack([exhaustive(x,n) for x,n in zip(scores,lengths.tolist())])
    errors={}
    for device in ("cpu","cuda") if torch.cuda.is_available() else ("cpu",):
        x=scores.to(device)
        result=singleton_scores(x,x.logsumexp(-1),lengths.to(device)).cpu().numpy()
        assert np.isneginf(result[:,0]).all()
        err=float(np.abs(result[:,1:]-ref).max())
        assert err<1e-5,(device,err)
        errors[device]=err
    print(json.dumps({"single_ctc_max_abs_error":errors,"feasible_paths":len(all_paths),
                      "cut_points":sorted(c),"normalized_faint_darkest":int(recovered.min())}))
if __name__=="__main__":
    main()
