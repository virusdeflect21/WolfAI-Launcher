"""WolfAI with independently predicted turn/strafe and movement speeds."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parent/'student'))
from wolfai.policy import WolfPolicy, HIDDEN_SIZE

# Captures preserve signed controls without change. The policy predicts five
# nonzero speed bins per direction, not an exact continuous motor output.
SPEEDS=np.array([48,96,140,280,400],dtype=np.int32)
SUCCESS=(1,6,9)

def encode_raw(raw):
    raw=np.asarray(raw)
    x,y,b=raw.T
    sign=lambda a:np.where(a<0,1,np.where(a>0,2,0))
    strafing=(b&2)!=0
    out=np.zeros((len(raw),9),dtype=np.int64)
    out[:,0]=sign(y)
    out[:,1]=np.where(strafing,0,sign(x))
    out[:,2]=np.where(strafing,sign(x),0)
    out[:,2]=np.where(b&4096,1,np.where(b&8192,2,out[:,2]))
    out[:,3]=(b&4)!=0
    out[:,4]=(b&1)!=0
    out[:,5]=(b&8)!=0
    for i in range(4):out[(b&(1<<(i+4)))!=0,6]=i+1
    out[:,7]=np.abs(np.abs(x)[:,None]-SPEEDS).argmin(1)
    out[:,8]=np.abs(np.abs(y)[:,None]-SPEEDS).argmin(1)
    return out

def decode(chosen):
    chosen=np.asarray(chosen)
    move,turn,strafe,run,shoot,interact,weapon=chosen[:,:7].T
    mx=np.where(turn!=0,turn,strafe)
    sign=lambda a:np.where(a==1,-1,np.where(a==2,1,0))
    sx=sy=np.where(run,280,140)
    if chosen.shape[1]==9:sx,sy=SPEEDS[chosen[:,7]],SPEEDS[chosen[:,8]]
    x=sign(mx)*sx
    y=sign(move)*sy
    btn=shoot|((strafe!=0)&(turn==0)).astype('i8')*2|run*4|interact*8
    btn |= np.where(weapon,1<<(weapon+3),0)
    return np.stack([x,y,btn],1).astype(np.int32)

class ExactPolicy(WolfPolicy):
    def __init__(self):
        super().__init__()
        self.speed=nn.ModuleList(nn.Linear(HIDDEN_SIZE,5) for _ in range(2))
        for m in self.speed:nn.init.zeros_(m.weight);nn.init.zeros_(m.bias)
    @classmethod
    def from_base(cls,path,device='cpu'):
        m=cls();b=WolfPolicy.load_weights(path)
        missing,extra=m.load_state_dict(b.state_dict(),strict=False)
        assert not extra and set(missing)=={'speed.0.weight','speed.0.bias','speed.1.weight','speed.1.bias'}
        return m.to(device).eval()
    def forward(self,pixels,previous,hidden=None):
        b,t=pixels.shape[:2]
        x=self.vision(pixels.flatten(0,1).permute(0,3,1,2).float().mul_(1/255)).reshape(b,t,-1)
        emb=[e(previous[...,i]) for i,e in enumerate(self.prev_action)]
        h,new=self.memory(torch.cat([x,*emb],dim=-1),hidden)
        logits=[head(h) for head in self.actor]
        # At zero residual, both axes have the exact original slow/fast speed.
        run=logits[3]
        off=torch.full_like(run[...,0],-20.)
        prior=torch.stack([off+run[...,0],off+run[...,0],run[...,0],run[...,1],off+run[...,1]],dim=-1)
        return logits+[head(h)+prior for head in self.speed],self.value(h).squeeze(-1),new

@torch.inference_mode()
def actions(model,frames,prior,hidden,temperature=0.):
    device=next(model.parameters()).device
    obs=torch.as_tensor(np.stack(frames),device=device)[:,None]
    prev=torch.as_tensor(prior,device=device,dtype=torch.int64)[:,None]
    logits,_,h=model(obs,prev,hidden)
    chosen=torch.stack([v[:,0].argmax(-1) if not temperature else
                        torch.distributions.Categorical(logits=v[:,0]/temperature).sample()
                        for v in logits],dim=-1).cpu().numpy()
    return decode(chosen),chosen[:,:7],h
