"""Single live choice, same generation, evidence and executor for every fit."""
import sys
import numpy as np
from . import train,judgment as j,fit,port,search
from .records import archive,read,total,measure,digest,canonical,require,FIRST

CONFIG={'untrained':(0,0),'paired-100':(1,0),'paired-1000':(10,0),
        'paired':(100,0),'value':(100,1),'shuffle':(100,2)}


def generate(x,y):
    port.check(x,y)
    u=search.paths()
    bank,z,p,s,w=j.proposals(x,y,u,False)
    f,o,_=j.features(np.asarray(x)[None],np.asarray(y,'u1')[None],u[None],p[None],np.array([s]))
    work=dict(w,context=digest(u.astype('<i4').tobytes()),features=digest(f.tobytes()),
              orientation=int(o[0,0]),coeff=float(s),members=digest(bank.tobytes()))
    return bank,z,f,o,work


def choose(h,inputs,name):
    bank,z,f,o,w=inputs
    b,col=CONFIG[name]
    weights=train.load(h,b)[col:col+1]
    score=j.predict(f,o,weights)[0]
    ids,utility=j.rank(z,score)
    win=int(ids[0])
    note=dict(w,score=name,h=h,n=100*b,model=digest(weights.tobytes()),winner=win,
              utilities=utility[:,0].tolist(),suggestions=digest(score.tobytes()))
    return search.unpack(bank[win]),note


def candidates(h,x,y):
    key=digest(canonical([x,y]))
    out={}
    inputs,c=measure(generate,x,y)
    for m in (*CONFIG,'identity'):
        if m=='identity':
            inputs,c=measure(generate,x,y)
        (s,w),v=measure(choose,h,inputs,'paired'if m=='identity'else m)
        out[m]=fit.package(s,w,total(c,v),key)
    require(all(out['identity'][k]==out['paired'][k]for k in ('raw','work','prefix')),'identity')
    return out


def unit(t,b):
    h=t['g']-FIRST
    z=fit.unit(t,lambda x,y:candidates(h,x,y),'paired')
    require(z['sha']==b['sha'],'tape')
    for suffix in ('','-cold'):
        old=b['arms']['consensus'+suffix]['work']
        for m in CONFIG:
            w=z['arms'][m+suffix]['work']
            require(old['proposals']==w['proposals'] and old['candidates']==w['ix'] and
                    old['context']==w['forecast'],'common candidates')
        require(z['arms']['untrained'+suffix]['s']==b['arms']['minimum'+suffix]['s'],'zero credit')
    return z


if __name__=='__main__':
    for b in sys.argv[1:]:
        t,r=read('buy-'+b),read('base-'+b)
        archive('choose-'+b,lambda g,k:unit(t[g,k],r[g,k]))
