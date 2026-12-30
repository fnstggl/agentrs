"""Grade, audit, and exactly replay the registered latch experiment."""
from pathlib import Path
from itertools import product
from random import Random
import sys,json,gzip,base64
import numpy as np
from .latch_verify import audit,_transition,_fit,_trace,_require
from .decide import structural

GROUPS=('recurring','unrelated','keep','relabel')
INDEX=np.random.default_rng(9241).integers(0,32,size=(20000,32))


def interval(values):
    a=np.array(values).reshape(32,3).mean(axis=1)
    l,u=np.quantile(a[INDEX].mean(axis=1),[.025,.975])
    return [float(t) for t in (a.mean(),l,u)]


def scores(rows,ref):
    return {k:dict(mean=float(np.mean([r[k] for r in rows])),
                   gap=interval([r[ref]-r[k] for r in rows])) for k in rows[0]}


def check(row):
    audit(row,clean=True)
    data=row['data']
    _require(list(map(lambda r:len(r[0]),data))==[5]*8+[6]*8+[7]*16,'budget')
    _require(all(len(w)==9 for w,y in row['questions']),'question length')
    def test(g,record,q):
        tab=_transition(g)
        rd=_fit([_trace(tab,w)[-1] for w,y in record],[y for w,y in record])
        right=sum(rd[_trace(tab,w)[-1]]==y for w,y in row['questions'])
        _require(right==256*q,'wrong secondary score')
    for n,group in row['curve'].items():
        for v in group.values():
            test(v['graph'],data[:int(n)],v['score'])
    for v in row['late'].values():
        test(v['graph'],data,v['score'])
    for alt in row['alternatives'].values():
        for n in (16,32):
            test(alt['graph'],data[:8]+alt['data']+data[16:n],alt[str(n)])
    for arm in [row,*row['alternatives'].values()]:
        record=arm['data'][8:16] if arm is row else arm['data']
        ev=arm['events']
        _require(len(record)==8 and len(ev)<=8 and [t['word'] for t in ev]==
                 [w for w,y in record[:len(ev)]],'wrong purchases')


def verify(folder,key,sources):
    from .latch_trial import case,history
    banks=history(sources,key)
    rows=list(map(json.loads,Path(folder,f'{key}.jsonl').read_text().splitlines()))
    _require(len(rows)==12,'incomplete history')
    for r,(i,kind) in zip(rows,product(range(3),GROUPS),strict=True):
        check(r)
        replay=case(key,i,kind,*banks)
        replay.pop('cpu_ns')
        r.pop('cpu_ns')
        _require(replay==r,'failed replay')
    print(key,'12 replays, 24 isolated exports')


def report(rows):
    _require([(r['history'],r['i'],r['kind']) for r in rows]==
             list(product(range(600,632),range(3),GROUPS)), 'coverage')
    result=dict(cpu_seconds=sum(x['cpu_ns'] for x in rows)/1e9)
    cold,lib,harm,edge=[1.,1.],[1.,1.],[],True
    for kind in GROUPS:
        group=[r for r in rows if r['kind']==kind]
        out=result[kind]={}
        out['prior']={n:scores([{a:v['score'] for a,v in r['curve'][n].items()}
                         for r in group],'own') for n in ('8','12','16')}
        out['purchases']={a:sum(r['work']['paid'] if a=='live' else
            r['alternatives'][a]['paid'] for r in group) for a in ('live',*group[0]['alternatives'])}
        out['counts']={k:sum(r['work'][k] for r in group)
                       for k in ('steps','cold_steps','forecast_steps','anchors','batch_steps','batch32_steps')}
        out['reconstructed']=sum(r['arms']['live']==r['arms']['cold'] for r in group)
        out['singleton']=sum(r['work']['remaining']==1 for r in group)
        out['perfect16']=sum(r['scores']['16']['live']==1 for r in group)
        for j,n in enumerate(('16','32')):
            q=scores([dict(r['scores'][n],**{a:v[n] for a,v in r['alternatives'].items()},
                       **({'late_'+a:v['score'] for a,v in r['late'].items()} if j else {}))
                       for r in group],'live')
            out[n]=q
            if kind in GROUPS[:2]:
                cold[j]=min(cold[j],*(q[a]['gap'][1] for a in q if a in
                     ('cold','batch','restart16','late_batch','late_restart')))
                lib[j]=min(lib[j],*(q[a]['gap'][1] for a in q if 'library' in a))
                edge &= (q['cut']['gap'][1]>0 and q['cut']['mean']<=q['library']['mean']
                         and q['restore']['gap']==[0,0,0])
            else:
                harm.append(max(-v['gap'][1] for v in q.values()))
    yes=all(result['recurring']['prior']['12'][a]['gap'][1]>0 and
          result['unrelated']['prior']['12'][a]['gap'][1]>-.02 for a in ('swapped','uniform'))
    result['gate']=dict(cold=cold,library=lib,harm=harm,edge=edge,selective12=yes,
                        signal=structural(cold,lib,harm,edge),promoted=False)
    return result


def unpack(folder):
    folder=Path(folder)
    blob=b''.join(p.read_bytes() for p in sorted(Path('.').glob('latch_fixed.gz.b64.*')))
    lines=gzip.decompress(base64.b64decode(blob)).splitlines(keepends=True)
    _require(len(lines)==384,'missing data')
    folder.mkdir()
    for j in range(32):
        (folder/f'{600+j}.jsonl').write_bytes(b''.join(lines[12*j:12*(j+1)]))


if __name__=='__main__':
    if sys.argv[1]=='unpack':
        unpack(sys.argv[2])
    elif len(sys.argv)==4:
        verify(sys.argv[1],int(sys.argv[2]),sys.argv[3])
    else:
        rows=[json.loads(line) for p in sorted(Path(sys.argv[1]).glob('*.jsonl'))
              for line in p.read_text().splitlines()]
        print(json.dumps(report(rows),indent=2,sort_keys=True))
