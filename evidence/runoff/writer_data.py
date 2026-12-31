"""Store the full public cohort and reconstruct joins with the prior pilot exactly."""
import json,sys
from pathlib import Path
from prefill.select_data import run,read
from work.route import canonical,digest
from lab.graph import check
from .archive import cases
from .rival import outcomes

HOME = Path(__file__).with_name('composition')
ORIGINAL = ('paid','local','16','32','cold','full')
PHASES = ('export','score','replay')


def paths():
    for i in range(120):
        for part in ((ORIGINAL if i<80 else ())+PHASES):
            yield f'{i:03}.{part}'


def groups():
    data = read(HOME,paths)
    local = [rows for rows in cases() if rows[0]['ix'][2]=='coverage']
    full = [rows for ix,tape,rows in outcomes() if ix[2]=='coverage']
    check(len(full)==len(local)==40)
    for i in range(120):
        fresh = i<80
        parts = {part:data[f'{i:03}.{part}'] for part in (ORIGINAL if fresh else ())+PHASES}
        if not fresh:
            a,b,c = local[i-80]
            p,q,r = full[i-80]
            parts.update(paid=a,local=b,cold=c,full=r)
            for phase,v in [('16',p),('32',q)]:
                d = dict(chosen=v['data'],timing=v['timing'])
                parts[phase] = dict(v,sha=digest(canonical(d)),data=d)
        g = (83100+i//5) if fresh else (82100+(i-80)//5)
        k = ('Keep','Flip','Local','Direct','Transit')[i%5]
        ix = [g,k,'coverage']
        for r in parts.values():
            check(r['ix']==ix and r['sha']==digest(canonical(r['data'])))
        check(parts['export']['sha']==parts['replay']['data']['identity'])
        check(parts['cold']['data']['truth']==parts['score']['data']['truth']==parts['full']['data']['truth'])
        yield i,ix,parts


if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]),HOME,paths)
