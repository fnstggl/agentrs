"""Recreate every emitted joint bank from paid inputs, including the bounded pair updates."""
import argparse
from pathlib import Path
import json
import gzip
if __package__:
    from .read_chain import chain
    from .read_tapes import archive,check,verify,pack,sha
    from . import read_rival as rr
else:
    from read_chain import chain
    from read_tapes import archive,check,verify,pack,sha
    import read_rival as rr

BUYERS=('rival','plain','wide','breadth','pairs')
KEYS=['rank_trials','surviving_ranks','classes','nodes','mask_work','leaves','exhausted']
CHAIN=['chain','chain_exact','chain_loss','repair_evaluations','pair_candidates',
       'pair_updates','pair_intersections','pair_changes']


def generate(root,b):
    for t,a,j in zip(*(archive(root,s+'-'+b) for s in ('buy','challenge','joint'))):
        check(t['sha']==a['sha']==j['sha'])
        verify(b,t)
        m,y=rr.registered(t)
        tab=None
        for n,suf in ((16,''),(32,'-cold')):
            u=j['arms']['learned'+suf]['work']
            if u['common']:
                continue
            if tab is None:
                tab=rr.choices(t['x'])[m]
            w=a['arms']['project'+suf]['work']
            check(u['work']==[w[k] for k in KEYS]+[0]*7+[w[k] for k in CHAIN]+[0]*10)
            check(bool(w['exhausted'])==u['exhausted'])
            group=rr.classes(tab[:n],y[:n],w)
            if w['exhausted']:
                ids,_=rr.support(group,y[:n],w,1024)
            else:
                ids=chain(group,y[:n],w)
            check(ids.shape==(1024,6) and ids.min()>=0 and ids.max()<40320)
            data=ids.astype('<u2').tobytes()
            check(sha(data)==u['bank'])
            yield dict(b=b,g=t['g'],k=t['k'],n=n,bank=data.hex(),sha=sha(data))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    a=p.parse_args()
    records=[]
    for buyer in BUYERS:
        records.extend(generate(a.root,buyer))
    check(len(records)==160)
    a.out.write_bytes(gzip.compress(pack(records),compresslevel=6,mtime=0))
    print(json.dumps(dict(records=len(records),sha=sha(records)),sort_keys=True))
