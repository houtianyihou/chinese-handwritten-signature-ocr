"""Use exhaustive alignments to check blank, duplicate, and exact CTC candidate scores."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import json
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sig_beam import PrefixBeam


def main():
    root=ROOT/"artifacts/sig_v2"
    beam=PrefixBeam(["","甲","乙"],root/"priors_from_train.json")
    rng=np.random.default_rng(2026)
    worst=0.0
    transcripts=0
    for _ in range(24):
        prob=rng.uniform(0.03,1,(3,3))
        prob/=prob.sum(1,keepdims=True)
        ref=defaultdict(float)
        for path in product(range(3),repeat=3):
            text=tuple(c for i,c in enumerate(path) if c and (i==0 or c!=path[i-1]))
            ref[text]+=float(prob[np.arange(3),path].prod())
        logp=np.ascontiguousarray(np.log(prob)[None],dtype=np.float32)
        idx=np.ascontiguousarray((-prob).argsort(axis=1)[None],dtype=np.int32)
        values=np.ascontiguousarray(np.take_along_axis(logp,idx,axis=-1))
        lengths=np.array([3],dtype=np.int32)
        pack=(idx,values,np.ascontiguousarray(logp[:,:,0]),lengths,np.array([40],dtype=np.int32))
        seq,lens,acoustic,_=beam.search(pack,{"alpha":0,"beta":0,"blank_bias":0},"general",out_k=10)
        exact=np.zeros_like(lens,dtype=np.float32)
        beam.lib.exact_candidates(1,3,3,10,logp.ctypes.data,lengths.ctypes.data,seq.ctypes.data,
                                  lens.ctypes.data,exact.ctypes.data)
        seen=set()
        for j,n in enumerate(lens[0]):
            if n<0:
                continue
            text=tuple(map(int,seq[0,j,:n]))
            target=float(np.log(ref[text]))
            seen.add(text)
            worst=max(worst,abs(float(exact[0,j])-target),abs(float(acoustic[0,j])-target))
        assert seen==set(ref) and (1,1) in seen and () in seen
        transcripts+=len(seen)
    if worst>2e-5:
        raise ValueError(f"CTC scoring error {worst}")
    result={"distributions":24,"paths_per_distribution":27,"transcripts_checked":transcripts,
            "max_abs_logprob_error":worst,"compared":["enumerated paths","native prefix beam","native fixed-transcript DP"]}
    (root/"protocol/beam_arithmetic.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)

if __name__=="__main__":
    main()
