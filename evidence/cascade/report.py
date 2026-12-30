"""Complete paired tables, stage coverage, observed headroom and counters."""
from collections import Counter
import base64
import lzma
import json
from pathlib import Path
from lab.graph import check
from rheology.report import inference
from .host import KINDS
from .choose import BUYERS
from .forward import words

ROOT=Path(__file__).parent


def read(h):
    blob=(ROOT/f'pilot-{h}.xz.b64').read_bytes()
    rows=list(map(json.loads,lzma.decompress(base64.b64decode(blob.strip(),validate=True)).splitlines()))
    check([(r['group'],r['kind']) for r in rows]==[(h,k) for k in KINDS])
    return rows


def aggregate():
    tables={}
    cost=Counter()
    peak=Counter()
    pairs={}
    rows=[r for h in range(8) for r in read(h)]
    for r in rows:
        check(set(r['paths'])==set(BUYERS))
        cost.update(dict(cpu=r['cpu'],wall=r['wall']))
        peak |= Counter({k:r[k] for k in ('peak','child')})
        for j in r['judge'].values():
            cost.update({f'judge_{k}':j[k] for k in ('cpu','child','elapsed','fits','programs','steps')})
        for p in r['paths'].values():
            n=len(p['paid'])
            check(n==32)
            cost.update(dict(tapes=n,inputs=30*n,outputs=7*n))
            s=p['session']
            cost['buy_cpu']+=s['cpu']
            check(len(s['commits'])==8)
            for b in (s['prefix'],*[q['inverse'] for q in p['solves'].values()]):
                cost.update({a:b[a] for a in ('work','extensions','interval_checks','capped',
                                             'transition_images','reach_images','reach_rows')})
                peak |= Counter({a:b[a] for a in ('work','survivors')})
            for tag,q in p['solves'].items():
                cost.update(dict(inverse_cpu=q['inverse']['cpu'],forward_cpu=q['forward']['cpu']))
                cost.update({f'forward_{k}':v for k,v in q['forward']['work'].items()})
                for a,z in p['scores'][tag].items():
                    check(0<=z['perfect']<=z['exact']<=128)
                    peak |= Counter({k:z[k] for k in ('nodes','bytes','cells')})
                check(p['scores'][tag]['reference']['perfect']==128)
    for kind in KINDS:
        items=[r for r in rows if r['kind']==kind]
        for b in BUYERS:
            key=kind+'/'+b
            paths=[r['paths'][b] for r in items]
            here=tables[key]={}
            here['support']=[[c['n'] for c in p['session']['commits']]+[
                p['session']['count'],p['solves']['32']['inverse']['survivors']] for p in paths]
            for n in ('16','32'):
                results=here[n]={}
                for name in paths[0]['scores'][n]:
                    out=[p['scores'][n][name] for p in paths]
                    results[name]={k:sum(x[k] for x in out) for k in ('exact','perfect','frames','absolute')}
                    best='inverse' if n=='16' else 'inverse32'
                    pairs[key+'/'+n+'/'+name]=[(s['exact']-p['scores'][n][best]['exact'])/128
                                              for s,p in zip(out,paths)]
                if kind in KINDS[:2]:
                    lost=Counter()
                    for r,p in zip(items,paths):
                        t=words(r['host'])
                        f=p['solves'][n]['forward']
                        if f['initial']==0:
                            lost['keep']+=1
                        else:
                            loss=next((i for i,q in enumerate(f['beam'],1) if t[:i] not in q['paths']),0)
                            lost[str(loss)]+=1
                    here['prune'+n]=dict(lost)
    return dict(tables=tables,cost=cost,maxima=peak,contrasts=inference(pairs))


if __name__=='__main__':
    print(json.dumps(aggregate(),sort_keys=True,separators=(',',':')))
