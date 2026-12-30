"""Read saved evidence, regrade each crossover, and replay from source history."""
from itertools import product
from pathlib import Path
import base64,gzip,json,sys
import numpy as np
from .latch_verify import _trace,_fit,_transition,_require,audit

GROUPS=('recurring','unrelated','keep','relabel')
INDEX=np.random.default_rng(17232).integers(0,32,size=(20000,32))


def interval(v):
    a=np.array(v).reshape(32,6).mean(axis=1)
    return [float(a.mean()),*np.quantile(a[INDEX].mean(axis=1),[.025,.975]).tolist()]


def verify(folder,k,sources):
    from .partition_trial import case,history
    banks=history(sources,k)
    records=Path(folder,f'{k}.jsonl').read_text().splitlines()
    for line,(i,kind) in zip(records,product(range(6),GROUPS),strict=True):
        r=json.loads(line)
        audit(r,clean=True)
        def grade(g,d,v):
            tab=_transition(g)
            f=_fit([_trace(tab,w)[-1] for w,y in d],[y for w,y in d])
            ok=sum(f[_trace(tab,w)[-1]]==y for w,y in r['questions'])
            _require(ok==256*v,'crossed score')
        grade(r['late']['graph'],r['data'],r['late']['score'])
        for a in r['receipt'].values():
            middle=a['block']
            data=r['data'][:8]+middle+r['data'][16:]
            _require(len(middle)==8 and [e['word'] for e in a['events']]==
                 [w for w,y in middle[:len(a['events'])]],'mismatched releases')
            for n,readers in a['results'].items():
                for name,val in readers.items():
                    grade(a['curves'][str(min(16,int(n)))][name],data[:int(n)],val)
        replay=case(k,i,kind,banks)
        for v in [r,replay]:
            v.pop('cpu_ns')
        _require(replay==r,'replay mismatch')
    print(k,'24 replays, 48 isolated deployments')


def summary(folder):
    rows=[json.loads(l) for p in sorted(Path(folder).glob('*.jsonl')) for l in p.read_text().splitlines()]
    _require([(r['history'],r['i'],r['kind']) for r in rows]==
          list(product(range(600,632),range(6),GROUPS)),'coverage')
    out=dict(cpu_seconds=sum(r['cpu_ns'] for r in rows)/1e9,promoted=False)
    for kind in GROUPS:
        group=[r for r in rows if r['kind']==kind]
        q=out[kind]={}
        for n in ('12','16','32'):
            values={f'{a}/{b}':[z['receipt'][a]['results'][n][b] for z in group]
                for a,v in group[0]['receipt'].items() for b in v['results'][n]}
            if n!='12':
                values.update({a:[z['scores'][n][a] for z in group] for a in group[0]['scores'][n]})
                _require(values['live']==values['protect/own'],'wrong deployment')
            if n=='32':
                values['late']=[z['late']['score'] for z in group]
            q[n]={a:dict(accuracy=float(np.mean(vals)),
                advantage=interval(np.array(values['protect/own'])-vals)) for a,vals in values.items()}
        q['work']={a:{k:sum(r['receipt'][a]['work'][k] for r in group)
              for k in ('forecasts','steps')} | dict(paid=sum(len(r['receipt'][a]['events']) for r in group))
              for a in group[0]['receipt']}
    def lb(g,a):
        return out[g]['16'][a+'/own']['advantage'][1]
    out['buyer_criterion']=(lb('recurring','ordinary')>0 and lb('unrelated','bank')>0
        and lb('recurring','bank')>-.02 and lb('unrelated','ordinary')>-.02
        and min(lb(g,a) for g in ('keep','relabel') for a in ('bank','ordinary'))>-.02)
    return out


if __name__=='__main__':
    if sys.argv[1]=='unpack':
        folder=Path(sys.argv[2])
        data=b''.join(p.read_bytes() for p in sorted(Path('.').glob('partition_fixed.xz.b64.*')))
        import lzma
        lines=lzma.decompress(base64.b64decode(data)).splitlines(keepends=True)
        _require(len(lines)==768,'missing cases')
        folder.mkdir()
        for j in range(32):
            (folder/f'{600+j}.jsonl').write_bytes(b''.join(lines[24*j:24*(j+1)]))
    elif len(sys.argv)>2:
        verify(sys.argv[1],int(sys.argv[2]),sys.argv[3])
    else:
        print(json.dumps(summary(sys.argv[1]),sort_keys=True,indent=2))
