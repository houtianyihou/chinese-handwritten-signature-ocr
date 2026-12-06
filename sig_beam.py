"""Native log-domain CTC prefix beam with train-only language and name priors."""
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent
P = ct.c_void_p
I = ct.c_int
F = ct.c_float


def _native():
    src = ROOT / "ctc_prefix.cpp"
    key = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    folder = ROOT / "artifacts/sig_v2/runtime"
    folder.mkdir(parents=True, exist_ok=True)
    binary = folder / ("ctc_prefix_" + key + ".so")
    if not binary.exists():
        fd, tmp = tempfile.mkstemp(prefix=".building_", dir=folder)
        os.close(fd)
        try:
            opts = ["-fopenmp"] if sys.platform.startswith("linux") else []
            subprocess.run(["c++","-O3","-std=c++17","-fPIC","-shared",*opts,str(src),"-o",tmp],check=True)
            os.replace(tmp,binary)
        finally:
            Path(tmp).unlink(missing_ok=True)
    lib = ct.CDLL(str(binary))
    lib.make_priors.argtypes = [I,P,P,P,P,I,P,P]
    lib.make_priors.restype = P
    lib.free_priors.argtypes = [P]
    lib.decode_batch.argtypes = [P,I,I,I,I,I,P,P,P,P,P,F,F,F,P,P,P,P]
    lib.decode_batch.restype = None
    lib.exact_candidates.argtypes = [I,I,I,I,P,P,P,P,P]
    lib.exact_candidates.restype = None
    return lib


class PrefixBeam:
    def __init__(self, chars, path):
        self.chars = chars
        priors = json.loads(Path(path).read_text())
        table = {char:i for i,char in enumerate(chars) if i}
        keys, values = [], []
        for prev, transitions in priors["bigram"].items():
            for token, logp in transitions.items():
                if prev in table and token in table:
                    keys.append((table[prev]<<32)|table[token])
                    values.append(logp)
        arrays = [np.array([priors["unigram"].get(c,priors["floor_logp"]) for c in chars],dtype='f'),
                  np.array([priors["unseen_transition_log_ratio"].get(c,0) for c in chars],dtype='f'),
                  np.array([priors["surname_log_bonus"] if c and c in priors["common_surnames"] else 0 for c in chars],dtype='f'),
                  np.array([priors["given_log_bonus"] if c and c in priors["common_given"] else 0 for c in chars],dtype='f')]
        keys = np.asarray(keys,dtype=np.uint64)
        values = np.asarray(values,dtype=np.float32)
        self.lib = _native()
        self.handle = self.lib.make_priors(len(chars),*(a.ctypes.data for a in arrays),len(keys),
                                           keys.ctypes.data,values.ctypes.data)

    def __del__(self):
        if getattr(self,"handle",None):
            self.lib.free_priors(self.handle)

    def search(self, pack, params, mode, out_k=1):
        ids, values, blanks, lengths, widths = pack
        b,t,k = ids.shape
        seq = np.zeros((b,out_k,t),dtype=np.int32)
        lens = np.full((b,out_k),-1,dtype=np.int32)
        acoustic = np.full((b,out_k),-np.inf,dtype=np.float32)
        prior = np.zeros_like(acoustic)
        names = np.ascontiguousarray((widths <= 320) & (mode == "signature"),dtype=np.int32)
        self.lib.decode_batch(self.handle,b,t,k,12,out_k,ids.ctypes.data,values.ctypes.data,blanks.ctypes.data,
                              lengths.ctypes.data,names.ctypes.data,params["alpha"],params["beta"],params["blank_bias"],
                              seq.ctypes.data,lens.ctypes.data,acoustic.ctypes.data,prior.ctypes.data)
        return seq,lens,acoustic,prior

    def texts(self, pack, params, mode):
        seq,lens,_,_ = self.search(pack,params,mode)
        return ["".join(self.chars[i] for i in line[0,:length[0]]) for line,length in zip(seq,lens)]
