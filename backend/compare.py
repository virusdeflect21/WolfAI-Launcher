"""Compare two completed WolfAI Launcher JSON benchmark files."""
import argparse,json
from pathlib import Path
from statistics import median
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('baseline',type=Path);p.add_argument('candidate',type=Path)
a=p.parse_args();old,new=(json.loads(f.read_text()) for f in (a.baseline,a.candidate))
for d in old,new:
    if not d.get('completed') or [r['seed'] for r in d['runs']]!=d['seeds_requested']:
        p.error('both benchmark files must contain complete runs in the declared seed order')
keys=('schema','episode','floor','difficulty','edition','asset_fingerprint','seeds_requested','step_limit')
if mismatched:=[k for k in keys if old.get(k)!=new.get(k)]:p.error('not a matched test: '+', '.join(mismatched))
def summarize(d):
    times=[r['seconds'] for r in d['runs'] if r['clear']]
    return {'checkpoint_id':d['checkpoint_sha256_family'],'clears':len(times),'median_clear_game_seconds':round(median(times),3) if times else None}
print(json.dumps(dict(attempts=len(old['runs']),baseline=summarize(old),candidate=summarize(new),
      candidate_only=sum(b['clear'] and not a['clear'] for a,b in zip(old['runs'],new['runs'])),
      baseline_only=sum(a['clear'] and not b['clear'] for a,b in zip(old['runs'],new['runs']))),indent=2))
