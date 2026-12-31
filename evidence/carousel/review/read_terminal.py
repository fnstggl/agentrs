"""Post-release terminal bounds. The examiner computes only counts and averages."""
import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import numpy as np
if __package__:
    from .read_motion import archive,device,jobs,require,sha,trajectory,verify
    from .read_factor import Law,forecast,on,unpack
else:
    from read_motion import archive,device,jobs,require,sha,trajectory,verify
    from read_factor import Law,forecast,on,unpack


def enumerate_mode(f,mode):
    if f.mass==0:
        return []
    require(f.mass<=10000)
    order=f.cliques[::-1]
    rows=[]
    def descend(selected):
        if len(selected)==7:
            rows.append((mode,*(int(f.ds[i][selected[i]]) for i in range(1,8))))
            return
        k,v,links=order[len(selected)]
        live=v>0
        for j,link in links.items():
            live &= link[:,selected[j]]>0
        for a in np.flatnonzero(live):
            descend(selected|{k:a})
    descend({})
    require(f.mass==len(rows)==len(set(rows)))
    return rows


def hist(v):
    return np.stack([(v==k).sum(0) for k in range(7)])


def audit(root):
    tapes=archive(root,'buy-rival')
    original=archive(root,'challenge-rival')
    grades=archive(root,'grade-challenge-rival')
    raw={}
    summaries={}
    for t,r,z in zip(tapes,original,grades):
        g,k=t['g'],t['k']
        if k in ('Keep','Code'):
            continue
        verify(t,'rival')
        x,y=t['x'],t['y']
        h=(y[0]-2)%7
        require(t['sha']==r['sha']==z['sha'])
        tape=[(u,(v-h)%7,on(u)) for u,v in zip(x,y) if on(u)]
        modes=[Law(i,tape,Counter()) for i in range(3)]
        sizes=[f.mass for f in modes]
        require(sizes==r['arms']['project-cold']['work']['masses'])
        rows=[a for i,f in enumerate(modes) for a in enumerate_mode(f,i)]
        require(sum(sizes)==len(rows)>0)
        boards=np.array(rows,dtype='u2')
        require(((forecast(x,boards)+h)%7==np.array(y)).all())
        # The true law and board enter only here as an inclusion check.
        truth,offset=device(g,k)
        require(offset==h and sum(unpack(b)==truth for b in boards)==1)
        tests=jobs(g)
        readings=np.hstack([forecast(a,boards) for a in tests])
        for b,check in zip(boards[::137],readings[::137]):
            require(np.array_equal(check,np.hstack([trajectory(unpack(b),a)[0][:,-1] for a in tests])))
        counts=hist(readings)
        known=hist(readings[boards[:,0]==truth[0]])
        denom=256*len(rows)
        # Upper bound for unrestricted classifiers and a tighter one if decisions
        # must come from the paid-compatible support. No new program is released.
        ceiling=int(counts.max(0).sum())
        same_support=int(counts[readings,np.arange(256)].sum(1).max())
        law_ceiling=int(known.max(0).sum())
        denominator_law=256*sizes[truth[0]]
        fixed={}
        revealed={}
        for name in ('project-cold','medoid-cold'):
            rec=z['arms'][name]['32']
            require(rec['head']==h and rec['ok'] and rec['artifact']==r['arms'][name]['sha'])
            values=(np.frombuffer(bytes.fromhex(rec['prediction']),'u1').astype(int)-h)%7
            fixed[name]=int(counts[values,np.arange(256)].sum())
            revealed["known_"+name]=int(known[values,np.arange(256)].sum())
        require(fixed['medoid-cold']<=same_support<=ceiling<=denom)
        require(fixed['project-cold']<=ceiling and max(revealed.values())<=law_ceiling)
        raw[f'{g} {k}']=dict(counts=sizes,denominator=denom,ceiling=ceiling,consistent=same_support,
                jobs_with_disagreement=int((counts.max(0)<len(rows)).sum()),
                known_law_denominator=denominator_law,known_law_ceiling=law_ceiling,
                digest=sha([rows,counts.tolist()]),**fixed,**revealed)
        dest=summaries.setdefault(k,Counter())
        for label,num in [('ceiling',ceiling),('consistent',same_support),*fixed.items()]:
            dest[label]+=Fraction(num,denom*8)
        for label,num in [('known_law_ceiling',law_ceiling),*revealed.items()]:
            dest[label]+=Fraction(num,denominator_law*8)
    return dict(cases=raw,means={k:{key:round(float(u),10) for key,u in w.items()}
                               for k,w in summaries.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    print(json.dumps(audit(parser.parse_args().root),separators=(',',':'),sort_keys=True))
