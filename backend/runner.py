"""Exclusive game process, deterministic model runner, and JSON benchmark."""
from __future__ import annotations
import argparse, hashlib, json, os, re, select, signal, socket, subprocess, sys, tempfile, time
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
POLICY=ROOT/'backend'/'policy'
STATE=Path(os.environ.get("XDG_STATE_HOME",str(Path.home()/'.local/state')))/'wolfai-launcher'
STEMS=('AUDIOHED','AUDIOT','GAMEMAPS','MAPHEAD','VGADICT','VGAGRAPH','VGAHEAD','VSWAP')
DIFFICULTY=('baby','easy','normal','hard')

def required(folder,ext):
    known={}
    want={f'{s}.{ext}'.casefold() for s in STEMS}
    for p in Path(folder).expanduser().iterdir():
        k=p.name.casefold()
        if k not in want or not p.is_file() or p.stat().st_size==0:continue
        if k in known:raise ValueError(f'Duplicate asset name: {p.name}')
        known[k]=p.resolve(strict=True)
    absent=sorted(want-set(known))
    if absent:raise ValueError('Missing or empty: '+', '.join(s.upper() for s in absent))
    return known

def session_name(s):
    if not re.fullmatch(r'[0-9a-fA-F]{16,96}',s):raise argparse.ArgumentTypeError('invalid session identifier')
    return s.lower()

def seed_type(x):
    n=int(x)
    if 0<=n<=2147483647:return n
    raise argparse.ArgumentTypeError('seed must be between 0 and 2147483647')

def asset_digest(folder,ext):
    h=hashlib.sha256()
    for name,path in sorted(required(folder,ext).items()):
        d=hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(1<<20),b''):d.update(chunk)
        h.update(name.encode()+b'\0'+d.digest())
    return h.hexdigest()

def stop_path(s):
    (STATE/'signals').mkdir(parents=True,exist_ok=True,mode=0o700)
    return STATE/'signals'/s

def stage(folder,working,ext):
    files=required(folder,ext)
    staging=working/'game'
    staging.mkdir()
    for key,path in files.items():(staging/key.upper()).symlink_to(path)
    (working/'config').mkdir()
    return staging

def command(a,staging,working,ai=False):
    level=(a.episode-1)*10+(a.floor-1)
    return [str(a.engine.resolve()),'--wolfdir',str(staging),'--configdir',str(working/'config'),
            '--windowed','--res','320' if ai else '960','200' if ai else '600',
            '--nowait','--norestore','--nobot','--tedlevel',str(level),'--'+DIFFICULTY[a.difficulty]]

def env_common(seed):
    env=os.environ.copy()
    for k in ('WOLFAI_CAPTURE','WOLFAI_CHANNEL','WOLFAI_NAV_REWARD','WOLFAI_NATIVE_RGB','WOLFAI_LIMIT','WOLFAI_MOOD'):
        env.pop(k,None)
    env['WOLFAI_SEED']=str(seed)
    return env

def finish(job):
    if job and job.poll() is None:
        job.terminate()
        try:job.wait(timeout=2)
        except subprocess.TimeoutExpired:job.kill();job.wait()

def manual(a,stage_dir,work,sentinel):
    env=env_common(a.seed)
    job=subprocess.Popen(command(a,stage_dir,work),env=env)
    try:
        while job.poll() is None and not sentinel.exists():time.sleep(.07)
        rc=job.poll()
        if rc not in (None,0):raise RuntimeError(f'AutoWolf exited with status {rc}; inspect its message above.')
        return {'mode':'manual','result':'stopped' if sentinel.exists() else 'closed'}
    finally:finish(job)

def model_hash(path):
    path=Path(path).resolve()
    digest=hashlib.sha256()
    if path.is_dir():path=path/'model.safetensors.index.json'
    def update(p):
        with p.open('rb') as src:
            for chunk in iter(lambda:src.read(1<<20),b''):digest.update(chunk)
    update(path)
    if path.name.endswith('.index.json'):
        shards=sorted(set(json.loads(path.read_text())['weight_map'].values()))
        if any(Path(x).name!=x for x in shards):raise ValueError('invalid checkpoint index')
        for name in shards:update(path.parent/name)
    return digest.hexdigest()

def run_ai(a,stage_dir,work,sentinel,net,show,s):
    import numpy as np
    import torch
    sys.path.insert(0,str(POLICY))
    from exact_policy import decode, SUCCESS
    pygame=None
    if show:
        os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT','1')
        import pygame
        pygame.display.init();pygame.font.init()
        surface=pygame.display.set_mode((800,540),pygame.RESIZABLE)
        pygame.display.set_caption('WolfAI — spectator (Space: pause • Esc: close)')
        font=pygame.font.SysFont('sans',22);clock=pygame.time.Clock()
    parent,child=socket.socketpair()
    parent.settimeout(12)
    high_r,high_w=os.pipe() if show else (-1,-1)
    env=env_common(s)
    env.update(SDL_VIDEODRIVER='dummy',SDL_AUDIODRIVER='dummy',SDL_RENDER_DRIVER='software',
               WOLFAI_CAPTURE=os.devnull,WOLFAI_LIMIT=str(a.limit),WOLFAI_CHANNEL=str(child.fileno()))
    fds=(child.fileno(),)
    if show:
        env['WOLFAI_NATIVE_RGB']=f'/proc/self/fd/{high_w}'
        fds+=(high_w,)
    job=None
    logfile=work/'engine.log'
    msg={}
    try:
        with logfile.open('wb') as log:
            job=subprocess.Popen(command(a,stage_dir,work,True),env=env,pass_fds=fds,stdout=log,stderr=log)
        child.close()
        if high_w>=0:os.close(high_w);high_w=-1
        low=parent.makefile('rb')
        previous=torch.zeros(1,1,7,dtype=torch.long); hidden=None
        noise=np.zeros(20,dtype=np.float32);noise_rng=np.random.default_rng(671001+s*707)
        paused=False; step=0
        with torch.inference_mode():
            while not sentinel.exists():
                if show:
                    full=bytearray()
                    end=time.monotonic()+12
                    while len(full)<192000:
                        if sentinel.exists():break
                        if time.monotonic()>end:raise RuntimeError('native framebuffer timed out')
                        if select.select([high_r],[],[],.12)[0]:
                            got=os.read(high_r,192000-len(full))
                            if not got:raise EOFError('engine closed native framebuffer')
                            full.extend(got)
                    if len(full)!=192000:break
                z=low.read(36+96*96*3)
                if len(z)!=36+96*96*3:raise EOFError('engine did not send a complete frame')
                meta=np.frombuffer(z[:36],dtype='<i4')
                game=np.frombuffer(z[36:],dtype=np.uint8).reshape(1,1,96,96,3)
                if meta[6]:
                    msg={'clear':int(meta[6]) in SUCCESS,'seed':s,'episode':a.episode,'floor':a.floor,
                         'difficulty':a.difficulty,'ticks':int(meta[7]),'seconds':round(float(meta[7])/70,4),
                         'steps':step,'status':int(meta[6]),'hp':int(meta[8])}
                if show:
                    img=pygame.image.frombuffer(bytes(full),(320,200),'RGB')
                    stop=False
                    hold=time.monotonic()+2.0 if msg else 0
                    while True:
                        for e in pygame.event.get():
                            if e.type==pygame.QUIT or (e.type==pygame.KEYDOWN and e.key==pygame.K_ESCAPE):stop=True
                            if e.type==pygame.KEYDOWN and e.key==pygame.K_SPACE:paused=not paused
                        if stop or sentinel.exists():break
                        sw,sh=surface.get_size();scale=min(sw/320,max(1,sh-34)/200)
                        w,h=max(1,int(320*scale)),max(1,int(200*scale))
                        surface.fill((16,21,29));surface.blit(pygame.transform.scale(img,(w,h)),((sw-w)//2,0))
                        outcome='CLEAR' if msg.get('clear') else 'END' if msg else 'PAUSED' if paused else 'LIVE'
                        caption=f'{outcome}  |  E{a.episode}M{a.floor}  |  Seed {s}  |  {meta[7]/70:.2f}s  |  HP {meta[8]}'
                        surface.blit(font.render(caption,True,(239,244,251)),(13,max(0,sh-29)))
                        pygame.display.flip()
                        if msg:
                            if time.monotonic()>=hold:break
                            clock.tick(30)
                        elif paused:clock.tick(30)
                        else:break
                    if stop:break
                if msg:break
                x=torch.from_numpy(game.copy())
                scores,hidden=net.logits(x,previous,hidden)
                noise[:]=.91*noise+.415*noise_rng.standard_normal(20)
                shift=torch.from_numpy(noise)*net.profile[-1]
                ptr=0;heads=[]
                for zt in scores:
                    end=ptr+zt.shape[-1]
                    heads.append((zt[0,0]+shift[ptr:end]).argmax());ptr=end
                chosen=torch.stack(heads)
                parent.sendall(decode(chosen.numpy()[None]).astype('<i4').tobytes())
                previous=chosen[None,None];step+=1
                if show:clock.tick(max(1,round(17.5*a.pace)))
        low.close()
        return msg or {'seed':s,'status':'stopped','steps':step,'clear':False}
    except (OSError,RuntimeError,EOFError) as e:
        history=logfile.read_text(errors='replace')[-1500:] if logfile.exists() else ''
        raise RuntimeError(f'{e}\n{history}'.rstrip()) from e
    finally:
        child.close();parent.close();finish(job)
        for fd in (high_r,high_w):
            if fd>=0:os.close(fd)
        if pygame:pygame.quit()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    stop=sub.add_parser('stop');stop.add_argument('--session',required=True,type=session_name)
    for verb in ('start','benchmark'):
        p=sub.add_parser(verb)
        p.add_argument('--assets',required=True,type=Path)
        p.add_argument('--engine',required=True,type=Path)
        p.add_argument('--model',type=Path,default=ROOT/'model')
        p.add_argument('--seed',type=seed_type,default=153)
        p.add_argument('--episode',type=int,choices=range(1,7),default=1)
        p.add_argument('--floor',type=int,choices=range(1,11),default=1)
        p.add_argument('--difficulty',type=int,choices=range(4),default=0)
        p.add_argument('--session',required=True,type=session_name)
        p.add_argument('--limit',type=int,choices=range(1,2001),default=2000,metavar='1..2000')
        p.add_argument('--edition',choices=('wl6','wl1'),default='wl6',help=argparse.SUPPRESS)
        if verb=='start':
            p.add_argument('--mode',choices=('ai','manual'),default='ai')
            p.add_argument('--pace',type=float,choices=(.5,1,2,4),default=1)
        else:p.add_argument('--count',type=int,choices=range(1,65),default=12,metavar='1..64')
    a=parser.parse_args();sentinel=stop_path(a.session)
    if a.action=='stop':sentinel.touch(mode=0o600);return
    # Session identifiers are unique per launch. Do not clear a Stop requested just before startup.
    if sentinel.exists():print('Stopped before startup.');sentinel.unlink();return
    if a.edition=='wl1' and a.episode!=1:parser.error('shareware is Episode 1 only')
    if a.action=='benchmark' and a.seed+a.count>2147483648:parser.error('seed batch exceeds supported range')
    def mark(*_):sentinel.touch(mode=0o600)
    signal.signal(signal.SIGTERM,mark);signal.signal(signal.SIGINT,mark)
    try:
        if a.action=='start' and a.mode=='manual':
            with tempfile.TemporaryDirectory(prefix='wolfai-play-') as d:
                work=Path(d);print(json.dumps(manual(a,stage(a.assets,work,a.edition),work,sentinel)))
        else:
            import torch
            sys.path.insert(0,str(POLICY))
            from reward_policy import RewardMoE
            torch.set_num_threads(min(5,max(1,os.cpu_count() or 1)))
            key=model_hash(a.model)
            print(f'Loading checkpoint {key[:12]} on CPU',flush=True)
            net=RewardMoE.load_weights(a.model)
            if a.action=='start':
                with tempfile.TemporaryDirectory(prefix='wolfai-watch-') as d:
                    work=Path(d);print(json.dumps(run_ai(a,stage(a.assets,work,a.edition),work,sentinel,net,True,a.seed)))
            else:
                target=STATE/'benchmarks';target.mkdir(parents=True,exist_ok=True)
                path=target/f'benchmark-{a.session}.json'
                report={'schema':1,'asset_fingerprint':asset_digest(a.assets,a.edition),'checkpoint_sha256_family':key,'episode':a.episode,'floor':a.floor,'difficulty':a.difficulty,
                        'edition':a.edition,'seeds_requested':list(range(a.seed,a.seed+a.count)),'step_limit':a.limit,'completed':False,'runs':[]}
                print(f'Writing benchmark JSON to {path}',flush=True)
                def save():
                    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.replace(path)
                save()
                for s in report['seeds_requested']:
                    if sentinel.exists():break
                    started=time.monotonic()
                    with tempfile.TemporaryDirectory(prefix='wolfai-bench-') as d:
                        work=Path(d);r=run_ai(a,stage(a.assets,work,a.edition),work,sentinel,net,False,s)
                    if r['status']=='stopped':break
                    r['wall_seconds']=round(time.monotonic()-started,3)
                    report['runs'].append(r);save();print(json.dumps(r))
                report['completed']=len(report['runs'])==a.count
                report['clears']=sum(x['clear'] for x in report['runs']);save()
                print(f"{report['clears']}/{len(report['runs'])} clears. Report: {path}",flush=True)
    finally:sentinel.unlink(missing_ok=True)

if __name__=='__main__':
    try:main()
    except (OSError,RuntimeError,ValueError,KeyError) as e:
        print(f'WolfAI backend: {e}',file=sys.stderr);sys.exit(1)
