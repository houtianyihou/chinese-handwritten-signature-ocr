"""Signature-specific visual Transformer and tied-weight causal rescoring decoder."""
import math

import torch
from torch import nn
import torch.nn.functional as F
from transformers import PPOCRV5MobileRecConfig, PPOCRV5MobileRecForTextRecognition

from infer import fuse_backbone


def padding_mask(lengths, time):
    return torch.arange(time,device=lengths.device)[None,:] >= lengths[:,None]


class LocalGlobalBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn_norm = nn.LayerNorm(256)
        self.attn = nn.MultiheadAttention(256,8,dropout=0.1,batch_first=True)
        self.conv_norm = nn.LayerNorm(256)
        self.conv = nn.Conv1d(256,256,3,padding=1,groups=256)
        self.ff_norm = nn.LayerNorm(256)
        self.ff = nn.Sequential(nn.Linear(256,512),nn.GELU(),nn.Dropout(0.1),nn.Linear(512,256))
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, padding):
        valid = ~padding.unsqueeze(-1)
        q = self.attn_norm(x)
        attn = self.attn(q,q,q,key_padding_mask=padding,need_weights=False)[0]
        x = (x + self.dropout(attn))*valid
        local = (self.conv_norm(x)*valid).transpose(1,2)
        x = (x + self.dropout(F.gelu(self.conv(local)).transpose(1,2)))*valid
        return (x+self.dropout(self.ff(self.ff_norm(x))))*valid


class CausalScorer(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.bos = classes
        self.eos = classes + 1
        self.special = nn.Parameter(torch.empty(2,120))
        nn.init.normal_(self.special,std=0.04)
        self.token_up = nn.Linear(120,256)
        self.input_norm = nn.LayerNorm(256)
        layer = nn.TransformerDecoderLayer(256,8,1024,dropout=0.1,activation="gelu",
                                           batch_first=True,norm_first=True)
        self.layers = nn.TransformerDecoder(layer,2,norm=nn.LayerNorm(256))
        self.to_vocab = nn.Linear(256,120)
        self.logit_bias = nn.Parameter(torch.zeros(classes+2))
        positions = torch.arange(1024)[:,None]
        angles = positions * torch.exp(torch.arange(0,256,2)*(-math.log(10000)/256))
        pos = torch.empty(1024,256)
        pos[:,0::2],pos[:,1::2] = angles.sin(),angles.cos()
        self.register_buffer("positions",pos,persistent=False)

    def forward(self,memory,lengths,input_ids,head_weights):
        if input_ids.shape[1]>len(self.positions):
            raise ValueError("Candidate longer than supported positional encoding")
        tied = torch.cat((head_weights,self.special),dim=0)
        embed = self.input_norm(self.token_up(F.embedding(input_ids,tied)))
        embed = embed + self.positions[:input_ids.shape[1]].to(embed.dtype)
        causal = torch.ones(input_ids.shape[1],input_ids.shape[1],dtype=torch.bool,device=memory.device).triu(1)
        out = self.layers(embed,memory,tgt_mask=causal,tgt_key_padding_mask=input_ids.eq(0),
                          memory_key_padding_mask=padding_mask(lengths,memory.shape[1]),tgt_is_causal=True)
        return F.linear(self.to_vocab(out),tied,self.logit_bias)


class SignatureTransformerRecognizer(nn.Module):
    def __init__(self,base,hybrid=False):
        super().__init__()
        fuse_backbone(base.model.backbone)
        self.base=base
        self.up_proj=nn.Linear(120,256)
        self.blocks=nn.ModuleList([LocalGlobalBlock() for _ in range(4)])
        self.final_norm=nn.LayerNorm(256)
        self.down_proj=nn.Linear(256,120)
        nn.init.zeros_(self.down_proj.weight)
        nn.init.zeros_(self.down_proj.bias)
        self.decoder=CausalScorer(base.head.head.out_features) if hybrid else None
        self.arch_version="sig_v2_stage4" if hybrid else "sig_v2_stage3"

    def encode_pixels(self,pixels,lengths):
        spatial=self.base.model(pixels).last_hidden_state
        feature=self.base.head.encoder(spatial).last_hidden_state
        mask=padding_mask(lengths,feature.shape[1])
        hidden=self.up_proj(feature)
        for layer in self.blocks:
            hidden=layer(hidden,mask)
        memory=self.final_norm(hidden).masked_fill(mask.unsqueeze(-1),0)
        return feature+self.down_proj(memory),memory

    def ctc_head(self,features):
        return self.base.head.head(features)

    def attention_logits(self,memory,lengths,tokens):
        if self.decoder is None:
            raise ValueError("This checkpoint does not contain a causal decoder")
        return self.decoder(memory,lengths,tokens,self.base.head.head.weight)

    def teacher_ids(self,sequences,device):
        size=max(map(len,sequences),default=0)+1
        inputs=torch.zeros((len(sequences),size),dtype=torch.long,device=device)
        targets=torch.full_like(inputs,-100)
        inputs[:,0]=self.decoder.bos
        for i,seq in enumerate(sequences):
            values=torch.as_tensor(seq,dtype=torch.long,device=device)
            inputs[i,1:1+len(seq)]=values
            targets[i,:len(seq)]=values
            targets[i,len(seq)]=self.decoder.eos
        return inputs,targets

    def attention_scores(self,memory,lengths,candidates):
        if not candidates:
            return memory.new_empty((0,),dtype=torch.float32)
        n=len(candidates)
        if memory.shape[0]==1 and n>1:
            memory=memory.expand(n,-1,-1)
        lengths=torch.as_tensor(lengths,dtype=torch.long,device=memory.device).reshape(-1)
        if len(lengths)==1:
            lengths=lengths.expand(n)
        if len(lengths)!=n or memory.shape[0]!=n:
            raise ValueError("Supply one memory/length per candidate, or a single broadcast memory")
        inputs,targets=self.teacher_ids(candidates,memory.device)
        logits=self.attention_logits(memory,lengths,inputs).float()
        mask=targets.ne(-100)
        vals=logits.log_softmax(-1).gather(-1,targets.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        return (vals*mask).sum(-1)


def load_sig_checkpoint(bundle,device):
    if bundle["arch_version"] not in {"sig_v2_stage3","sig_v2_stage4"}:
        raise ValueError("Unsupported signature architecture")
    config=PPOCRV5MobileRecConfig.from_dict(bundle["config"])
    model=SignatureTransformerRecognizer(PPOCRV5MobileRecForTextRecognition(config),
                                         hybrid=bundle["arch_version"]=="sig_v2_stage4")
    model.load_state_dict(bundle["state"])
    device=torch.device(device)
    model.to(device).eval()
    model.base.model.to(memory_format=torch.channels_last)
    return model,bundle["characters"],device
