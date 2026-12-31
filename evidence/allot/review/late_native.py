"""Supplemental shared native replay on one predetermined dynamic pair."""
from allot.review.check_orders import archive,sha,canonical,check
from allot.challenge import fit
from pathlib import Path

def replay(folder):
    cases=archive(folder,'tapes','late')
    fits=archive(folder,'challenge','late')
    out=[]
    for i in (3,4):
        x,y=(cases[i]['data'][key] for key in ('x','y'))
        for n in (16,32):
            (kind,v),bill=fit(x[:n],y[:n])
            logged=fits[i]['caps'][str(n)]
            m=logged['models']['challenge']
            check(kind==m['kind'] and v==m['v'] and bill==logged['bill'],'shared native replay')
            out.append([cases[i]['g'],cases[i]['k'],n,sha([kind,v,bill])])
    return out

if __name__=='__main__':
    print(canonical(replay(Path('allot'))).decode())
