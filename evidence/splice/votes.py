"""Decision-only exact diagnostics from measured rows. No exported program."""
import json
from time import process_time
from pathlib import Path
from work.route import canonical,commit_once,digest
from lab.graph import check
from .obscured import LAWS,draw,A
from .cold_latent import solve,prepare

ROOT=Path(__file__).parent


def vote(rows,queries):
    parts=[]
    report={}
    for k in (3,4):
        start=process_time()
        r=solve(k,A,rows,queries)
        counts=r['forecasts']
        text=None
        if r['count']:
            text=''.join(str(int(b>a)) for a,b in counts)
        report[str(k)]=dict(pred=text,count=r['count'],sha=digest(canonical(counts)),
                       visits=r['stats']['visits'],cpu=process_time()-start)
        if r['complete']:
            parts.append((k**(k*A)*2**k,counts))
    if len(parts)==2 and any(x['count'] for x in report.values()):
        (a,three),(b,four)=parts
        report['mix']=''.join(str(int(b*(q-p)+a*(s-r)>0))
                              for (p,q),(r,s) in zip(three,four,strict=True))
    else:
        report['mix']=None
    return report


if __name__=='__main__':
    prepare()
    out=[]
    folder=ROOT/'.cache'/'votes'
    folder.mkdir(exist_ok=True,parents=True)
    for law in LAWS:
        for i in range(32):
            p=folder/f'{law}-{i}.json'
            if not p.exists():
                _,rows,q=draw('test-pair',law,i)
                commit_once(p,canonical(dict(law=law,index=i,by=[vote(rows[:n],q) for n in (16,32)])))
            r=json.loads(p.read_bytes())
            check((r['law'],r['index'])==(law,i))
            out.append(r)
        print(law,[sum(c['by'][j]['mix'] is None for c in out[-32:]) for j in (0,1)],flush=True)
    path=ROOT/'votes.json'
    if path.exists():
        old=json.loads(path.read_bytes())
        for data in (old,out):
            for case in data:
                for b in case['by']:
                    for k in ('3','4'):
                        b[k].pop('cpu')
        check(old==out)
    else:
        commit_once(path,canonical(out))
