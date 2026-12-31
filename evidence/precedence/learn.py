"""Freeze bindings and compare paired practice paths on the same public evidence."""
import sys
from . import guide
from .records import FIRST,read,archive,require,canonical,digest,measure,total

LEARN={'live':('true',10000),'start':('true',0),'hundred':('true',100),
       'thousand':('true',1000),'shift':('shift',10000),'repeat':('repeat',10000),
       'blind':('blind',10000),'disabled':('disabled',0)}
EDITS=('cut','sham','restore')


def unit(t,model):
    require(t['sha']==digest(canonical([t['x'],t['y']])),'tape')
    arms={}
    for label,(kind,n) in LEARN.items():
        theta,read_cost=model[kind if kind!='disabled' else 'true',n]
        x,y=t['x'][:16],t['y'][:16]
        out,fee=measure(guide.release,x,y,theta,kind)
        charge=total(read_cost,fee)
        arms[label]=dict(out,cost=charge)
        if label=='live':
            copy,extra=measure(guide.release,x,y,theta,kind)
            require(copy==out,'replay at 16')
            arms['identity']=dict(copy,cost=total(read_cost,extra))
            for edit in EDITS:
                alt,work=measure(guide.issue,out['spec'],out['work'],out['prefix'],edit)
                arms[edit]=dict(alt,cost=total(charge,work))
            require(arms['restore']['raw']==out['raw'],'restore')
        if label in ('live','disabled'):
            full,build=measure(guide.release,t['x'],t['y'],theta,kind)
            arms[label+'-cold']=dict(full,cost=total(read_cost,build))
            heavy,bill=measure(guide.release,t['x'],t['y'],theta,kind,8,6144)
            arms[label+'-long-cold']=dict(heavy,cost=total(read_cost,bill))
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms)


def run(name):
    t=read('buy-'+name)
    models={}
    def do(g,k):
        if g not in models:
            models[g]=guide.priors(g-FIRST)
        return unit(t[g,k],models[g])
    archive('learn-'+name,do)


if __name__=='__main__':
    for name in sys.argv[1:]:
        run(name)
