from pathlib import Path
import argparse,hashlib,re
from zipfile import ZipFile,ZIP_DEFLATED
p=argparse.ArgumentParser(description='Package the launcher, source, and model, without game data.')
p.add_argument('--linux',type=Path,required=True)
p.add_argument('--windows',type=Path)
a=p.parse_args()
root=Path(__file__).resolve().parent.parent
release=root/'release'
release.mkdir(exist_ok=True)
version=re.search(r'^version = "([^"]+)"$',(root/'Cargo.toml').read_text(),re.M).group(1)
static=['LICENSE','THIRD_PARTY_NOTICES.txt','README.md','Cargo.toml','Cargo.lock']
paths=[root/x for x in static]
for d in ('backend','model','src','ui','examples','tools'):
    paths.extend(f for f in (root/d).rglob('*') if f.is_file() and not f.is_symlink() and '__pycache__' not in f.parts and f.suffix!='.pyc')
assert not any(f.suffix.lower() in ('.wl6','.wl1','.sod','.sdm','.wl3') for f in paths)
def write(label,binaries,extra=()):
    filename=release/f'WolfAI-Launcher-v{version}-{label}.zip'
    with ZipFile(filename,'w',ZIP_DEFLATED,compresslevel=6) as zipf:
        prefix='WolfAI-Launcher/'
        for f in sorted(paths):zipf.write(f,prefix+f.relative_to(root).as_posix())
        for f in extra:zipf.write(root/f,prefix+f)
        for f,n in binaries:
            if not f.is_file():raise FileNotFoundError(f)
            zipf.write(f,prefix+n)
    with ZipFile(filename) as check:
        assert check.testzip() is None
        assert not any(s.lower().endswith(('.wl6','.wl1','.sod','.sdm','.wl3')) for s in check.namelist())
        assert all(any(s.endswith(name) for s in check.namelist()) for name in ('model.safetensors.index.json','backend/backend.sh'))
    print(filename,filename.stat().st_size)
    return filename
built=[write('linux-x64',[(a.linux,'wolfai-launcher')])]
if a.windows:
    built.append(write('windows-x64',[(a.windows,'wolfai-launcher.exe'),(a.linux,'wolfai-launcher')],['Launch-WSL.cmd']))
(release/'SHA256SUMS.txt').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n' for f in built))
