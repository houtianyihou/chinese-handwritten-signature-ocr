"""Exact CTC forward sums and teacher-forced parallel attention scoring of top-10 candidates."""
import threading

import numpy as np
import torch


def attention_candidate_scores(p, memory, length, candidates):
    """Likelihood with one host-to-device copy for all K teacher-forced sequences."""
    count=len(candidates)
    positions=max(map(len,candidates))+1
    fields=np.zeros((2,count,positions),dtype=np.int64)
    fields[0,:,0]=p.model.decoder.bos
    fields[1,:,:]=-100
    for i,seq in enumerate(candidates):
        n=len(seq)
        fields[0,i,1:n+1]=seq
        fields[1,i,:n]=seq
        fields[1,i,n]=p.model.decoder.eos
    packed=torch.from_numpy(fields).to(p.device)
    lengths=torch.full((count,),int(length),device=p.device,dtype=torch.long)
    def run(mem, sizes, tokens):
        with torch.autocast(p.device.type,dtype=torch.bfloat16,enabled=p.device.type=="cuda"):
            outputs=p.model.attention_logits(mem.expand(count,-1,-1),sizes,tokens[0]).float()
        targets=tokens[1]
        logp=outputs.log_softmax(-1).gather(-1,targets.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        return (logp*targets.ne(-100)).sum(-1)
    # Repeated short signature shapes reuse the same exact forward operator graph.
    # Long lines use eager execution and cannot grow the signature graph cache.
    if p.device.type!="cuda" or count!=10 or memory.shape[1]!=40 or positions>8:
        return run(memory,lengths,packed)
    key=(positions,memory.dtype,torch.cuda.current_stream(p.device).cuda_stream)
    guard=p.__dict__.setdefault("_attention_graph_lock",threading.Lock())
    with guard:
        cache=p.__dict__.setdefault("_attention_graphs",{})
        if key not in cache:
            if len(cache)<8:
                cache[key]=None
            return run(memory,lengths,packed)
        if cache[key] is None:
            mem=memory.clone(); sizes=lengths.clone(); tokens=packed.clone()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,capture_error_mode="thread_local"):
                answer=run(mem,sizes,tokens)
            cache[key]=(graph,mem,sizes,tokens,answer)
        graph,mem,sizes,tokens,answer=cache[key]
        mem.copy_(memory); sizes.copy_(lengths); tokens.copy_(packed)
        graph.replay()
        return answer.clone()


def score_hypotheses(p, pack, logits, logz, memory, mode, max_gap):
    seq,lens,acoustic,prior = p.beam.search(pack,p.params,mode,out_k=10)
    ranks = acoustic + p.params["alpha"]*prior + p.params["beta"]*lens
    gaps = ranks[:,0]-ranks[:,1]
    records = [{"greedy":line[0,:n[0]].tolist(),"gap":float(gap)}
               for line,n,gap in zip(seq,lens,gaps)]
    uncertain = np.flatnonzero(gaps < max_gap)
    if not len(uncertain):
        return records
    sub_seq = np.ascontiguousarray(seq[uncertain])
    sub_lens = np.ascontiguousarray(lens[uncertain])
    sub_sizes = np.ascontiguousarray(pack[3][uncertain])
    # Token zero is present in padding (or add it explicitly); it must be local index zero.
    tokens = np.unique(np.concatenate((np.array([0],dtype='i'),sub_seq.ravel())))
    indices = torch.as_tensor(uncertain,device=p.device)
    token_index = torch.as_tensor(tokens,device=p.device,dtype=torch.long)
    # Index both axes at once to avoid duplicating the dense full-vocabulary tensor.
    values = logits[indices[:,None,None], torch.arange(logits.shape[1],device=p.device)[None,:,None],
                    token_index[None,None,:]] - logz[indices,:,None]
    bias = p.params["blank_bias"]
    if bias:
        adjustment = torch.log1p(torch.exp(values[:,:,0])*float(np.expm1(bias)))
        values = values-adjustment[:,:,None]
        values[:,:,0] += bias
    compact = values.contiguous().cpu().numpy()
    local = np.ascontiguousarray(np.searchsorted(tokens,sub_seq),dtype=np.int32)
    exact = np.empty_like(sub_lens,dtype=np.float32)
    b,t,c = compact.shape
    p.beam.lib.exact_candidates(b,t,c,seq.shape[1],compact.ctypes.data,sub_sizes.ctypes.data,
                                local.ctypes.data,sub_lens.ctypes.data,exact.ctypes.data)
    # One fixed K-candidate pass for each source image: its autoregressive score
    # is independent of candidate lengths and grouping in neighboring requests.
    for j,i in enumerate(uncertain):
        row = [sub_seq[j,k,:n].tolist() for k,n in enumerate(sub_lens[j]) if n>=0]
        leng = sub_lens[j,:len(row)]
        base = exact[j,:len(row)] + p.params["alpha"]*prior[i,:len(row)] + p.params["beta"]*leng
        attn=attention_candidate_scores(p,memory[i:i+1],int(sub_sizes[j]),row)
        records[i].update(candidates=row,ctc_prior=base.tolist(),attention=attn.float().cpu().tolist())
    return records


def pick_texts(records,chars,weight,gap=None):
    texts=[]
    for row in records:
        ids=row["greedy"]
        should_rescore = weight and "attention" in row and (gap is None or row["gap"]<gap)
        if should_rescore:
            scores=np.asarray(row["ctc_prior"])+weight*np.asarray(row["attention"])
            ids=row["candidates"][int(scores.argmax())]
        texts.append("".join(chars[i] for i in ids))
    return texts
