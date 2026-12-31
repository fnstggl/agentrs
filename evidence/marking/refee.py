"""Supplement the missing standalone frozen sign fee. Never alter a historical charge."""
import gzip,json,sys
from .late import specials,branches
from .records import read,measure,total,eligible,canonical,require,pack,commit_once,path
from .logic import fit


def check(t,d,r):
    require(t['sha']==d['sha']==r['sha'],'case')
    fees={}
    for name,(x,y) in branches(t).items():
        q,fee=measure(fit,d['base'],x,y)
        old=r['rows'][name]['frozen']
        require(q==old['head'],'fresh sign')
        original=d['base']['cost']
        new=total(original,fee)
        high=total(original,d['rows'][name]['fee'])
        require(old['ok']==(eligible(new) and eligible(t['cost'],10)) and
                old['ok']==(eligible(high) and eligible(t['cost'],10)),'eligibility changed')
        fees[name]=dict(refit=fee,combined=new,comparison=high)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],reverse=t.get('reverse'),fees=fees)


def regenerate():
    t,f,q=read('tapes-ent'),read('late'),read('late-grade')
    out=[check(t[i],f[i],q[i]) for i in t]
    for a,b in zip(specials('pairs'),specials('pairs-grade'),strict=True):
        for x,y in zip(a['items'],b['items'],strict=True):
            out.append(check(x['tape'],x['fit'],y))
    require(len(out)==72,'rows')
    return out


if __name__=='__main__':
    if '--save' in sys.argv:
        commit_once(path('refee'),pack(regenerate()))
    out=json.loads(gzip.decompress(path('refee').read_bytes()))
    rows=[z for v in out for z in v['fees'].values()]
    print(len(rows),sum(v['refit']['cpu'] for v in rows),
          max(v['combined']['cpu'] for v in rows),max(v['comparison']['cpu'] for v in rows))
