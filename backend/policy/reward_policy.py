"""Single neural policy with outcome-tuned action calibration."""
import torch
from torch import nn
from loop_moe import LoopMoE
from exact_policy import ExactPolicy

class RewardMoE(LoopMoE):
    def __init__(self):
        super().__init__()
        self.register_buffer('profile',torch.zeros(10))
    @classmethod
    def initialize(cls, original, imitation):
        m=cls()
        base=LoopMoE.from_original(original)
        src=LoopMoE.load_weights(imitation)
        names=('embed.','kv.','shared.','pass_embedding','to_residual.')
        state=base.state_dict()
        for k,v in src.state_dict().items():
            if k.startswith(names):
                state[k]=v
        missing,extra=m.load_state_dict(state,strict=False)
        assert missing==['profile'] and not extra
        return m.eval()
    def hidden_views(self,pixels,previous,hidden):
        vision=self.features(pixels)
        base,new=self.memory(torch.cat([vision,*[e(previous[...,i]) for i,e in enumerate(self.prev_action)]],-1),
                             hidden[0] if hidden is not None else None)
        y=self.embed(base)
        bank=torch.cat((hidden[1],y),1) if hidden is not None else y
        b,t,d=y.shape; s=bank.shape[1]
        k,v=(z.view(b,s,4,32).transpose(1,2) for z in self.kv(bank).chunk(2,-1))
        dist=torch.arange(s-t,s,device=y.device)[:,None]-torch.arange(s,device=y.device)[None]
        mask=(dist>=0)&(dist<32)
        for i in range(self.depth):
            y,_,_=self.shared(y+self.pass_embedding[i],k,v,dist.clamp(0,31),mask)
        return base,self.to_residual(y),(new,bank[:,-31:])
    def logits(self,pixels,previous,hidden=None,profile=None):
        a,d,new=self.hidden_views(pixels,previous,hidden)
        p=self.profile.expand(a.shape[0],-1) if profile is None else profile
        hs=[]
        for i, head in enumerate(self.actor):
            z=head(a+p[:,None,0:1]*d)
            if i==0:
                z[...,1]+=p[:,None,1]; z[...,2]+=p[:,None,2]
            if i==1:z[...,0]+=p[:,None,3]
            if i==2:z[...,0]+=p[:,None,4]
            if i==3:z[...,1]+=p[:,None,5]
            if i==4:z[...,1]+=p[:,None,6]
            if i==5:z[...,1]+=p[:,None,7]
            if i==6:z[...,1:]+=p[:,None,8:9]
            hs.append(z)
        return hs,new
    def forward(self,pixels,previous,hidden=None):
        hs,new=self.logits(pixels,previous,hidden)
        return hs,torch.zeros_like(hs[0][...,0]),new
