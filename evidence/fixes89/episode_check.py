"""Exercise the pinned stopping loop, Live slicing, listen and part with CPU doubles.
The tiny population encodes its actual input labels. This is not a CUDA emulator.
"""
import ast
import copy
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from check import sources,extract

DIGEST={
    "stopping":"a10bfac959a5fa3c5cf67d0e684128f7fc98f434297f8b5b7aebe36e6841555a",
    "carried":"cbf8d30a883b14ff8337726221da9b138ab9bd9aa2bed93c5e228a6b93091b49",
    "parts":"381f4faf71a11a198f32a1c3366fca5cf51129b1e9c3164965a6631dc8f8f7b9",
}

class RNG:
    def __init__(self,*args): pass
    def initial_seed(self): return 2
    def manual_seed(self,seed): return self

class Mask(np.ndarray):
    def nonzero(self):
        return np.flatnonzero(np.asarray(self))[:,None]

class Ledger:
    def __init__(self,at,ys):
        self.at,self.ys=at,ys
    def view(self): return {}
    def close(self): pass
    def only(self,i): return Ledger(self.at[i],self.ys[i])
    def buy(self,j): return np.take_along_axis(self.ys,j,axis=1)

class Reader:
    kinds=(0,)
    key=9
    source=None
    def begin(self,shop,g):
        self.shop=shop
        self.B=len(shop.at)
        self.given=self.columns=self.count=shop.at
        self.memory=(shop.at,)
        self.eps={}
        self.now=None
        self.j=self.y=np.zeros((self.B,0),int)
    def ask(self,n):
        self.believe()
        return np.tile(np.arange(n)+self.j.shape[1],(self.B,1)),None
    def gain(self,rows): return np.ones(self.B)
    def believe(self):
        if self.now is None:
            self.halves=[((self.y.copy(),),np.zeros(self.B))]
            self.weigh()
        return self.now
    def weigh(self):
        self.now=self.halves[0][0][0]

def read(path):
    data=Path(path).read_bytes()
    assert hashlib.sha256(data).hexdigest()==DIGEST[Path(path).stem]
    return ast.parse(data)

def run(root):
    scope=dict(np=np,Reader=Reader,Ledger=Ledger,copy=copy,SimpleNamespace=NS,
               torch=NS(no_grad=lambda:lambda f:f,cat=np.concatenate,Generator=RNG),PREFIX=8)
    extract(read(root/'src/swm2/v3gpu/stopping.py'),['episode'],scope)
    loc=root/'experiments/swm3/v3'
    for file,cls,method in [('carried','Material','listen'),('parts','Parts','part')]:
        tree=read(loc/(file+'.py'))
        body=next(t for t in tree.body if isinstance(t,ast.ClassDef) and t.name==cls)
        setattr(Reader,method,extract(body,[method],scope)[method])
    for fixed,tree in enumerate(sources('gpu',loc/'twins.py')):
        Live=extract(tree,['Live'],scope)['Live']
        def trial(stops,change=False):
            labels=np.arange(96).reshape(4,24)
            if change:
                labels[:,16:]+=100
            actor=Live()
            actor.rule=lambda t,w,i:(np.array(stops)[i]>t).view(Mask)
            done,_,_=scope['episode'](actor,Ledger(np.arange(4),labels),NS(lots=(8,8,8)),RNG())
            result={}
            for ids,p,s in done:
                q=p.part(p.kinds,12)
                population=q.believe()
                for i,a,y in zip(ids,population,p.y,strict=True):
                    assert y.tolist()==labels[i,:8*stops[i]].tolist()
                    assert a.tolist()==y[:len(a)].tolist()
                    result[int(i)]=a.tolist()
            return result
        mixed=trial([0,1,2,3])
        last=trial([0,1,2,3],True)
        lengths=[8+len(mixed[i]) for i in range(4)]
        assert lengths==[8,16,24,32 if fixed else 24]
        assert mixed[3]==trial([3]*4)[3]
        assert all(mixed[i]==last[i] for i in range(3))
        assert (mixed[3]!=last[3])==bool(fixed)
        print('patched' if fixed else 'base',lengths,'final answers reached generator:',mixed[3]!=last[3])

if __name__=='__main__':
    if not __debug__:
        raise ValueError('assertions required')
    run(Path(sys.argv[1]))
