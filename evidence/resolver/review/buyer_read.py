"""Verify reported online changes against the full-path readback and replay."""
import json
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import acquire_read as a
else:
    import acquire_read as a
m=a.m
check=m.check


def details(folder):
    names=a.ARMS
    saved=json.loads((a.HERE/'dialogue.json').read_bytes())
    raw=(folder/'buyer_comparison.json').read_bytes()
    report=json.loads(raw)
    replay=m.archive(folder,'replay','earned')
    digests={'replay-earned.json.gz':m.sha((folder/'replay-earned.json.gz').read_bytes())}
    coverage={}
    for name in names:
        path=folder/f'compact-{name}.json.gz'
        digests[path.name]=m.sha(path.read_bytes())
        receipt=saved['buyers'][name]
        check(receipt['compact']==digests[path.name],'unchanged compact')
        rows=json.loads(m.gzip.decompress(path.read_bytes()))['cases']
        stats=np.zeros((3,6))
        for i,(row,z) in enumerate(zip(rows,report['decisions'][name],strict=True)):
            check((z['g'],z['k'])==(row['g'],row['k']),'pair')
            if name=='earned':
                check(replay[i]['sha']==row['data']['sha'] and replay[i]['requests']==32,'replay')
                m.allowed(replay[i]['cost'],float('inf'))
            d=row['data']
            votes=np.array([v['forecast'] for v in d['events'][1:]])
            errors=np.square(votes-np.array(d['y'][1:])[:,None])
            windows=errors[:15].mean(0),errors[15:].mean(0)
            for j,other in enumerate(names):
                diff=[]
                for n,e in enumerate(d['events'][1:],1):
                    word=a.b.menu(n)[0][e['choice'][j][0]]
                    changed=word!=d['x'][n]
                    check(changed==(e['choice'][j][0]!=e['index']),'duplicate index')
                    diff.append(changed)
                first=None
                if name!=other:
                    key='-'.join(sorted((name,other),key=names.index))
                    first=saved['first'][key][i]
                    counts=receipt['local_disagreements'][key][i]
                    check(counts==[sum(diff[:15]),sum(diff[15:])],'disagreement')
                log=z['changes'][other]
                check((first,sum(diff),sum(diff[:15]),sum(diff[-8:]))==
                    tuple(log[q] for q in ('first','changed','through16','last8')),'counts')
                a.u.close(log['brier'],[window[j] for window in windows])
                stats[j]+=[sum(diff[:15]),sum(diff[15:]),sum(diff[-8:]),int(first is not None),
                           windows[0][j],windows[1][j]]
        coverage[name]={k:dict(through16=int(x),late=int(y),last8=int(z),different=int(n),
             mse=[p/40,q/40]) for k,(x,y,z,n,p,q) in zip(names,stats)}
    check(report['sources']==digests and m.timing(replay)==report['identity'],'replay timing')
    return dict(digest=m.sha(raw),sources=digests,timing=m.timing(replay),results=coverage)


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('resolver')
    print(m.canonical(details(folder)).decode())
