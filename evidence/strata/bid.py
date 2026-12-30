"""Generate and edit a paid question from public measurements only."""
import numpy as np
import torch
from lab.graph import check
from work.route import digest
from . import buyer,model,pooled,probe,utility,compile as graph
from .buyer import sha

POLICIES=(*buyer.BUYERS,'replay','coverage','direct','disagree','plan','pair',
          'credit','single','early','zero','shifted','blind')
LEARNED=('credit','single','early','zero','shifted','blind')


def blind_bank():
    # A fixed sample from the public prior. No conditioning on the opening.
    paths=model.random()[:48].tolist()
    bank=[[*p,m] for p in paths for m in (0,1)]
    return bank,[1/96]*96,{}


def materials(rows):
    obs,flip=graph.normalize(rows)
    if flip:
        return [graph.OLD],[1.],{}
    bank,mass,info=pooled.bank(obs,fast=True)
    if model.fits(graph.OLD,obs):
        bank.append(graph.OLD)
        mass=[v*.5 for v in mass]+[.5]
    return bank,mass,info


def menu(step,u,v,bank,p):
    hits=model.field([s[:2] for s in bank])
    mode=np.asarray([g[2] for g in bank])
    offers=buyer.candidates(u,v,hits,p,step)
    word,stats=probe.propose(bank,p,offers)
    return hits,mode,[*offers,word],stats


def reference(step):
    return np.random.default_rng(793310+step).integers(192,size=(utility.REFERENCE,48))


def shared(offers,anchor,field,mode,p,step):
    goals=reference(step)
    x,g,e,q=utility.describe(offers,anchor,field,mode,p,goals)
    elite=np.column_stack([np.round(v,12).argsort(kind='stable')[-2:][::-1]
                        for v in [e,*g.T]]).ravel().tolist()
    edits=utility.edits(offers,elite,field,p,np.random.default_rng(973104+step),96)
    extra=utility.describe(edits,anchor,field,mode,p,goals)
    return offers+edits,(np.concatenate([x,extra[0]]),np.concatenate([g,extra[1]]),
               np.concatenate([e,extra[2]]),np.concatenate([q,extra[3]],axis=1))


def score(kind,nets,step,inputs,p):
    x,g,e,q=inputs
    horizon=int(step<15 and kind not in ('plan','single'))
    if kind in LEARNED:
        with torch.no_grad():
            key='credit' if kind=='single' else kind
            out=nets[key](torch.from_numpy(x)).numpy().astype(float)
        pref=out[:,horizon]
    elif kind in ('pair','plan'):
        pref=g[:,horizon]
    else:
        check(kind=='disagree')
        # Reconstruct exact histogram masses rather than float32 features.
        index=q+33*np.arange(q.shape[1])
        hist=np.bincount(index.ravel(),weights=np.repeat(p,q.shape[1]),
                         minlength=q.shape[1]*33).reshape(-1,33)
        pref=1-(hist**2).sum(1)
    # Entropy is a deterministic secondary criterion when preferences tie.
    rank=np.lexsort((np.arange(len(e)),-np.round(e,12),-np.round(pref,12)))
    j=int(rank[0])
    return j,dict(values=digest(pref.astype('<f8').tobytes()),count=len(pref),
              score=float(pref[j]),second=float(pref[rank[1]]),horizon=horizon+1,
              entropy=float(e[j]),best_entropy=float(e.max()),plan=g[j].tolist(),pick=j)


def replacements(question):
    hist=np.bincount(question,minlength=193)[:192]
    token=int(hist.argmax()) if hist.max() else 192
    return [[k if a==token else a for a in question] for k in range(193)]


def refined(kind,step,u,v,anchor,bank,mass,nets):
    p=np.asarray(mass,dtype='d')
    p=p/p.sum()
    field,mode,baseline,native=menu(step,u,v,bank,p)
    if kind=='direct':
        return baseline[-1],native['expected'],dict(native=native,count=len(baseline),
             menu=sha(baseline),predictions=0)
    offers,x=shared(baseline,anchor,field,mode,p,step)
    first,common=score(kind,nets,step,x,p)
    words=[offers[first],*replacements(offers[first])]
    extra=utility.describe(words,anchor,field,mode,p,reference(step))
    best,choice=score(kind,nets,step,extra,p)
    check(abs(x[2][first]-extra[2][0])<1.e-10 and np.array_equal(x[3][:,first],extra[3][:,0]))
    expected=np.bincount(extra[3][:,best],weights=p,minlength=33).tolist()
    return words[best],expected,dict(native=native,count=len(offers)+len(words),
                  menu=sha(offers),edits=sha(words),first=offers[first],common=common,final=choice,
                  inputs=digest(x[0].tobytes()+extra[0].tobytes()),
                  predictions=len(bank)*(len(offers)+len(words)+3*(2+utility.REFERENCE)))


def fixed(kind,step,start,passive,coded):
    if kind=='replay':
        return start[step-8]
    check(kind=='coverage')
    order=np.random.default_rng(881324).permutation(192).tolist()
    return (order+order[:64])[32*(step-8):32*(step-7)]


def decide(kind,rows,start,passive,plan,nets):
    step=len(rows)
    check(8<=step<16 and kind in POLICIES)
    i=step-8
    u,v=passive[i],plan[i]
    if kind in buyer.BUYERS:
        return buyer.choose(kind,rows,u,v)
    # The sealer hashes the tape after blind and fixed actions. Neither
    # the tape nor its hash is passed to these proposal functions.
    if kind in ('replay','coverage'):
        q=fixed(kind,step,start,passive,plan)
        a=model.predict([graph.OLD],[q])[0,0]
        info=dict(count=1,menu=sha([q]),predictions=1)
        bank,mass,stats=[graph.OLD],[1.],{}
        expected=np.eye(33)[a].tolist()
    else:
        bank,mass,stats=blind_bank() if kind=='blind' else materials(rows)
        anchor=plan[i+1] if i<7 else [192]*32
        q,expected,info=refined(kind,step,u,v,anchor,bank,mass,nets)
    check(len(q)==32 and len(expected)==33 and min(expected)>=0 and abs(sum(expected)-1)<1.e-8)
    return dict(question=q,expected=expected,stats=stats,bank=sha(bank),weights=sha(mass),
             prefix=sha(rows),head=int(rows[0][1]==64),**info)
