"""Cumulative service deadlines on actual stored priority programs."""
from . import host,grade
from .records import require,read,archive,total,eligible


def evaluate(t,z):
    g,k=t['g'],t['k']
    require(t['sha']==z['sha'],'buyer')
    x=host.goals(g)
    gold=host.goal_bits(*host.device(g,k),x)
    arms={}
    for m,calls in z['methods'].items():
        fees=[]
        out={}
        for n in sorted(map(int,calls)):
            a=calls[str(n)]
            v=grade.grade_one(t,a,n,x,gold)
            fees.append(v['fee'])
            price=total(a['cost'],*fees)
            if not eligible(price):
                v.update(ok=False,q=0.)
            out[n]=dict(v,cumulative=price,moves=n*26)
        arms[m]=out
    return dict(g=g,k=k,sha=t['sha'],arms=arms)


if __name__=='__main__':
    t,z=read('buy-active'),read('service')
    archive('grade-service',lambda g,k:evaluate(t[g,k],z[g,k]))
