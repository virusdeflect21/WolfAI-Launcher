"""WolfAI from-scratch pixel CNN and recurrent action policy."""
from pathlib import Path
import os
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

ACTION_SIZES=(3,3,3,2,2,2,5)
ACTION_NAMES=('move','turn','strafe','run','shoot','interact','weapon')
FRAME_SHAPE=(96,96,3)
HIDDEN_SIZE=320

class ResidualBlock(nn.Module):
    def __init__(self,a,b,stride):
        super().__init__()
        self.main=nn.Sequential(nn.Conv2d(a,b,3,stride,1,bias=False),nn.GroupNorm(8,b),nn.SiLU(),nn.Conv2d(b,b,3,1,1,bias=False),nn.GroupNorm(8,b))
        self.skip=nn.Identity() if a==b and stride==1 else nn.Conv2d(a,b,1,stride,bias=False)
    def forward(self,x):
        return torch.nn.functional.silu(self.main(x)+self.skip(x))

class WolfPolicy(nn.Module):
    """Pixels [B,T,96,96,3] and prior-action integers [B,T,7]."""
    def __init__(self):
        super().__init__()
        self.vision=nn.Sequential(nn.Conv2d(3,32,5,2,2,bias=False),nn.GroupNorm(8,32),nn.SiLU(),ResidualBlock(32,48,2),ResidualBlock(48,64,2),ResidualBlock(64,96,2),ResidualBlock(96,128,2),nn.AdaptiveAvgPool2d(3),nn.Flatten(),nn.Linear(1152,256),nn.LayerNorm(256),nn.SiLU())
        self.prev_action=nn.ModuleList(nn.Embedding(n,8) for n in ACTION_SIZES)
        self.memory=nn.GRU(256+8*len(ACTION_SIZES),HIDDEN_SIZE,batch_first=True)
        self.actor=nn.ModuleList(nn.Linear(HIDDEN_SIZE,n) for n in ACTION_SIZES)
        self.value=nn.Linear(HIDDEN_SIZE,1)
    @property
    def parameter_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    def forward(self,pixels,previous,hidden=None):
        if pixels.ndim!=5 or tuple(pixels.shape[2:])!=FRAME_SHAPE or previous.shape!=(*pixels.shape[:2],len(ACTION_SIZES)):
            raise ValueError('invalid pixels or previous-action shape')
        b,t=pixels.shape[:2]
        x=self.vision(pixels.flatten(0,1).permute(0,3,1,2).float().mul_(1/255)).reshape(b,t,-1)
        emb=[e(previous[...,i]) for i,e in enumerate(self.prev_action)]
        h,hidden=self.memory(torch.cat([x,*emb],dim=-1),hidden)
        return [head(h) for head in self.actor],self.value(h).squeeze(-1),hidden
    @torch.inference_mode()
    def act_batch(self,pixels,previous,hidden,*,deterministic=True,temperature=1.):
        device=next(self.parameters()).device
        x=torch.as_tensor(np.asarray(pixels),device=device)[:,None]
        a=torch.as_tensor(previous,device=device,dtype=torch.long)[:,None]
        logits,_,hidden=self(x,a,hidden)
        chosen=torch.stack([l[:,0].argmax(-1) if deterministic else Categorical(logits=l[:,0].float()/temperature).sample() for l in logits],dim=-1)
        return chosen.cpu().numpy(),hidden
    def act(self,pixels,previous=None,hidden=None,*,deterministic=True,temperature=1.):
        if previous is None: previous=np.zeros(len(ACTION_SIZES),dtype=np.int64)
        a,h=self.act_batch(np.asarray(pixels)[None],np.asarray(previous)[None],hidden,deterministic=deterministic,temperature=temperature)
        return a[0],h
    def save_weights(self,path,fp16=False):
        from safetensors.torch import save_file
        path=Path(path); partial=path.with_suffix(path.suffix+'.tmp')
        save_file({k:(v.detach().cpu().half() if fp16 and v.is_floating_point() else v.detach().cpu()).contiguous() for k,v in self.state_dict().items()},str(partial))
        os.replace(partial,path)
    @classmethod
    def load_weights(cls,path,device='cpu'):
        from safetensors.torch import load_file
        model=cls()
        path=Path(path)
        if path.is_dir():path=path/'model.safetensors.index.json'
        if path.name.endswith('.index.json'):
            import json
            names=json.loads(path.read_text())['weight_map']
            if any(Path(n).name!=n for n in names.values()):raise ValueError('unsafe shard path')
            state={}
            for n in dict.fromkeys(names.values()):
                shard=load_file(str(path.parent/n),device='cpu')
                if set(shard)!={k for k,v in names.items() if v==n}:raise ValueError('shard index mismatch')
                state.update(shard)
        else:state=load_file(str(path),device='cpu')
        model.load_state_dict(state,strict=True)
        return model.to(device).eval()
