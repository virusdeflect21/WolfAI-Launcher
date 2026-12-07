"""Pixel-conditioned causal action language model; no external decision maker."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from exact_policy import ExactPolicy, HIDDEN_SIZE

class SharedBlock(nn.Module):
    def __init__(self, d=128, n=4, width=256):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.q = nn.Linear(d, d, bias=False)
        self.mix = nn.Linear(d, d, bias=False)
        self.norm = nn.LayerNorm(d)
        self.router = nn.Linear(d, n, bias=False)
        self.experts = nn.ModuleList(nn.Sequential(nn.Linear(d, width), nn.SiLU(),
                                                  nn.Linear(width, d)) for _ in range(n))
        self.bias = nn.Parameter(torch.zeros(4, 32))
    def forward(self, h, k, v, distances, mask):
        b,t,d = h.shape
        q = self.q(self.ln(h)).view(b,t,4,32).transpose(1,2)
        att = q @ k.transpose(-1,-2) / math.sqrt(32)
        att = (att + self.bias[:,distances][None]).masked_fill(~mask, float('-inf'))
        h = h + self.mix((att.softmax(-1) @ v).transpose(1,2).reshape(b,t,d))
        x = self.norm(h).reshape(-1,d)
        p = self.router(x).softmax(-1)
        g,s = p.max(-1)
        delta = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            j = (s==i).nonzero().flatten()
            if j.numel():
                delta = delta.index_copy(0,j,expert(x[j])*g[j,None])
        share = F.one_hot(s,len(self.experts)).float().mean(0)
        aux = len(self.experts)*(p.mean(0)*share).sum()
        return h + delta.view_as(h),aux,share.detach()

class LoopMoE(ExactPolicy):
    def __init__(self):
        super().__init__()
        self.embed=nn.Linear(HIDDEN_SIZE,128)
        self.kv=nn.Linear(128,256,bias=False)
        self.shared=SharedBlock()
        self.pass_embedding=nn.Parameter(torch.zeros(3,128))
        self.to_residual=nn.Linear(128,HIDDEN_SIZE,bias=False)
        nn.init.zeros_(self.to_residual.weight)
        self.depth = 3
        self.balance = None
        self.usage = None

    def features(self,pixels):
        b,t=pixels.shape[:2]
        return self.vision(pixels.flatten(0,1).permute(0,3,1,2).float().mul_(1/255)).reshape(b,t,-1)
    def forward(self,pixels,previous,hidden=None):
        return self.from_features(self.features(pixels),previous,hidden)
    def from_features(self,vision,previous,hidden=None):
        base,new=self.memory(torch.cat([vision,*[e(previous[...,i]) for i,e in enumerate(self.prev_action)]],dim=-1),
                             hidden[0] if hidden is not None else None)
        y=self.embed(base)
        bank=torch.cat((hidden[1],y),1) if hidden is not None else y
        b,t,d=y.shape; s=bank.shape[1]
        k,v=(z.view(b,s,4,32).transpose(1,2) for z in self.kv(bank).chunk(2,-1))
        distance=torch.arange(s-t,s,device=y.device)[:,None]-torch.arange(s,device=y.device)[None]
        mask=(distance>=0)&(distance<32)
        aux=[];usage=[]
        for i in range(self.depth):
            y,l,u=self.shared(y+self.pass_embedding[i],k,v,distance.clamp(0,31),mask)
            aux.append(l);usage.append(u)
        self.balance=torch.stack(aux).mean()
        self.usage=torch.stack(usage).mean(0)
        h=base+self.to_residual(y)
        logits=[head(h) for head in self.actor]
        run=logits[3]; off=torch.full_like(run[...,0],-20.)
        prior=torch.stack([off+run[...,0],off+run[...,0],run[...,0],run[...,1],off+run[...,1]],dim=-1)
        return logits+[head(h)+prior for head in self.speed],self.value(h).squeeze(-1),(new,bank[:,-31:])

    @classmethod
    def from_original(cls, path):
        student=cls()
        src=ExactPolicy.from_base(path)
        missing,extra=student.load_state_dict(src.state_dict(),strict=False)
        assert not extra and all(k.startswith(('embed.','kv.','shared.','pass_embedding','to_residual.')) for k in missing)
        return student
