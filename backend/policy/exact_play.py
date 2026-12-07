"""Unassisted rollouts and AutoWolf interventions in the same native engine."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import numpy as np
import torch

from exact_policy import ExactPolicy, WolfPolicy, actions, encode_raw, SUCCESS
from collections import deque

REC=36+96*96*3
DIFFICULTIES=('baby','easy','normal','hard')
SENTINEL=np.array([0,0,-1],dtype='<i4').tobytes()

class Session:
    def __init__(self,args,seed,teacher):
        self.tmp=tempfile.TemporaryDirectory(prefix='wolf-exact-',dir=args.work)
        self.log=open(Path(self.tmp.name)/'engine.log','w+b')
        self.sock,other=socket.socketpair()
        self.sock.settimeout(20)
        env=dict(os.environ, SDL_VIDEODRIVER='dummy',SDL_AUDIODRIVER='dummy',SDL_RENDER_DRIVER='software',
                 WOLFAI_CAPTURE=os.devnull,WOLFAI_SEED=str(seed),WOLFAI_MOOD=str((63,31,61)[seed%3]),
                 WOLFAI_LIMIT=str(args.limit),WOLFAI_CHANNEL=str(other.fileno()))
        cmd=[str(args.engine.resolve()),'--wolfdir',str(args.assets.resolve()),'--configdir',self.tmp.name,
             '--windowed','--res','320','200','--nowait','--norestore','--tedlevel',str(args.floor),
             '--'+DIFFICULTIES[args.difficulty]]
        if not teacher:cmd+=['--nobot']
        try:
            self.job=subprocess.Popen(cmd,env=env,pass_fds=(other.fileno(),),stdout=self.log,stderr=self.log)
        finally:other.close()
        self.reader=self.sock.makefile('rb')

    def read(self):
        raw=self.reader.read(REC)
        if len(raw)!=REC:
            self.log.seek(0)
            raise RuntimeError('engine ended without complete frame: '+self.log.read()[-450:].decode(errors='replace'))
        return np.frombuffer(raw[:36],'<i4').copy(),np.frombuffer(raw[36:],'u1').reshape(96,96,3).copy()

    def write(self,raw):
        self.sock.sendall(SENTINEL if raw is None else np.asarray(raw,dtype='<i4').tobytes())

    def close(self):
        if self.job.poll() is None:
            try:self.job.wait(timeout=.1)
            except subprocess.TimeoutExpired:self.job.kill();self.job.wait()
        self.reader.close();self.sock.close();self.log.close();self.tmp.cleanup()

def run(args,model,fallback=None):
    logs=[]; all_seeds=range(args.seed,args.seed+args.runs)
    rng=np.random.default_rng(args.seed)
    start=time.monotonic()
    for i in range(0,args.runs,args.workers):
        seeds=all_seeds[i:i+args.workers]
        sessions=[Session(args,s,args.teacher or args.collect) for s in seeds]
        try:
            count=len(sessions);prior=np.zeros((count,7),dtype=np.int64);hidden=None
            header_frames=[s.read() for s in sessions]
            live=np.ones(count,bool); takeover=np.zeros(count,np.int32); steps=np.zeros(count,np.int32)
            buf=[([],[],[]) for _ in range(count)]
            hist=[deque(maxlen=18) for _ in range(count)]
            remaining=np.zeros(count,dtype=np.int32)
            cooldown=np.zeros(count,dtype=np.int32)
            alt_hidden=None
            while live.any():
                frames=[x[1] for x in header_frames]
                if args.teacher:
                    cmds=np.zeros((count,3),dtype=np.int32);newprior=prior
                else:
                    cmds,newprior,hidden=actions(model,frames,prior,hidden,args.temperature)
                if fallback is not None:
                    alt_cmds,alt_prior,alt_hidden=actions(fallback,frames,prior,alt_hidden,0.)
                    for j in np.flatnonzero(live):
                        # Only a coarse region of the current/earlier visual observation.
                        view=frames[j][12:68:4,12:84:4].astype(np.int16)
                        h=hist[j]
                        if cooldown[j]>0:
                            cooldown[j]-=1
                        elif len(h)==h.maxlen and max(np.abs(view-h[k]).mean() for k in (0,5,11,17))<3.:
                            remaining[j]=32
                            cooldown[j]=96
                        h.append(view)
                        if remaining[j]>0:
                            cmds[j],newprior[j]=alt_cmds[j],alt_prior[j]
                            remaining[j]-=1
                for j in np.flatnonzero(live):
                    meta,frame=header_frames[j]
                    teach=None
                    if args.teacher or args.collect:
                        if args.collect:
                            x,y,p=buf[j]
                            x.append(frame);y.append(meta[:3].copy());p.append(prior[j].copy())
                        if args.teacher or takeover[j]>0 or rng.random()<args.intervention/12:
                            if not args.teacher:
                                takeover[j]=takeover[j]-1 if takeover[j]>0 else 11
                            teach=meta[:3]
                    if args.self_replay:
                        x,y,p=buf[j]
                        x.append(frame);y.append(cmds[j].copy());p.append(prior[j].copy())
                    sessions[j].write(cmds[j] if teach is None else None)
                    prior[j]=newprior[j] if teach is None else encode_raw(teach[None])[0,:7]
                    steps[j]+=1
                for j in np.flatnonzero(live):
                    meta,frame=sessions[j].read();header_frames[j]=(meta,frame)
                    if meta[6]:
                        end=int(meta[6]);live[j]=False
                        data=dict(seed=seeds[j],steps=int(steps[j]),ticks=int(meta[7]),hp=int(meta[8]),
                                  status=end,success=end in SUCCESS)
                        logs.append(data);print(json.dumps(data),flush=True)
                        if args.collect or (args.self_replay and data['success']):
                            x,y,p=buf[j]
                            name=(args.collect/f'correction-{seeds[j]}.npz' if args.collect else
                                  args.self_replay/f'fast-replay-{seeds[j]}.npz')
                            np.savez_compressed(name,
                                                obs=np.asarray(x),raw_controls=np.asarray(y),prior=np.asarray(p))
        finally:
            for s in sessions:s.close()
    return dict(attempts=len(logs),successes=sum(x['success'] for x in logs),
                seconds=time.monotonic()-start,seed=args.seed,floor=args.floor,difficulty=args.difficulty,
                temperature=args.temperature,teacher=args.teacher,intervention=args.intervention if args.collect else 0,
                results=logs)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('weights');p.add_argument('--base',action='store_true');p.add_argument('--teacher',action='store_true')
    p.add_argument('--collect',type=Path);p.add_argument('--self-replay',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--engine',type=Path,default=Path('build/AutoWolf'));p.add_argument('--assets',type=Path,default=Path('assets'))
    p.add_argument('--work',type=Path,default=Path('rollout-work'));p.add_argument('--runs',type=int,default=12)
    p.add_argument('--workers',type=int,default=8);p.add_argument('--threads',type=int,default=2);p.add_argument('--limit',type=int,default=2000)
    p.add_argument('--floor',type=int,default=0);p.add_argument('--difficulty',type=int,default=0);p.add_argument('--seed',type=int,default=160)
    p.add_argument('--fallback-model',type=Path);p.add_argument('--temperature',type=float,default=0.);p.add_argument('--intervention',type=float,default=.55)
    p.add_argument("--loop-moe",action="store_true")
    args=p.parse_args()
    if args.runs<=0 or args.workers<=0 or args.limit<=0 or args.temperature<0 or not 0<=args.intervention<=1:
        p.error('invalid rollout parameters')
    args.work.mkdir(exist_ok=True,parents=True)
    if args.teacher and args.fallback_model:p.error('fallback is a student-only evaluation mode')
    if args.self_replay and (args.collect or args.teacher):p.error('self-replay must be unassisted')
    if args.collect:args.collect.mkdir(exist_ok=True,parents=True)
    if args.self_replay:args.self_replay.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    model=None if args.teacher or args.loop_moe else (WolfPolicy if args.base else ExactPolicy).load_weights(args.weights)
    if args.loop_moe:
        from loop_moe import LoopMoE
        if args.teacher or args.base or args.fallback_model: p.error("choose a single policy")
        model=LoopMoE.load_weights(args.weights)
    fallback=ExactPolicy.load_weights(args.fallback_model) if args.fallback_model else None
    summary=run(args,model,fallback)
    summary['fallback_model']=str(args.fallback_model) if args.fallback_model else None
    args.out.write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='results'}),flush=True)
if __name__=='__main__':main()
