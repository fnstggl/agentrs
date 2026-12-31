"""Metered acquisition. Only a callback crosses from host to investigator."""
from functools import lru_cache
import sys
import torch
import numpy as np
from lab.alias_value import describe
from lab.alias_writer import features,quantize
from . import simple,pooled,compose
from .train import writer
from .prefer import ARMS,load_value,predict
from .acquire import ROOT,restart,measure,episode
from .host import port,source
from work.route import digest,canonical,commit_once,require

BUY = ARMS+('split',)


def menu(step):
    rng = np.random.default_rng(440100+step)
    return rng.choice(np.arange(1,4095),size=256,replace=False),rng


@lru_cache(1)
def sets():
    rules = pooled.rules()
    terms,inv = np.unique(rules,return_inverse=True)
    inv = inv.reshape(rules.shape)
    z = np.zeros((len(terms),pooled.N//8),np.uint8)
    ids = np.arange(pooled.N)
    for col in inv.T:
        np.bitwise_or.at(z,(col,ids//8),np.left_shift(np.uint8(1),(ids%8).astype('u1')))
    return terms,[int.from_bytes(r,'little') for r in z]


@lru_cache(4096)
def activated(mask):
    terms,bits = sets()
    out = 0
    for j in np.flatnonzero(((terms>>12)&mask)==(terms&4095)):
        out |= bits[j]
    return out


def split(p,masks,reverse):
    # Start with all rules predicting zero. Each hit replaces sign mass
    # with its opposite, under both orientations.
    n = p.count
    base = int(sum(m for m,g in zip(p.masses,p.groups) if g[1]))
    buckets = []
    for law,err in enumerate(p.errors):
        if reverse and law==0:
            continue
        for t in np.flatnonzero(p.freq[law]):
            delta = 15**(n-int(t))-15**int(t)
            if delta:
                buckets.append((delta,int.from_bytes(np.packbits(err==t,bitorder='little'),'little')))
    positive = []
    for value in masks:
        b = activated(int(value))
        positive.append(base+sum(d*(r&b).bit_count() for d,r in buckets))
    i = min(range(len(masks)),key=lambda j:abs(p.z-2*positive[j]))
    return i,positive[i]/p.z,digest(canonical(positive))


def setup(buyer):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if buyer=='split':
        for n in range(6,16):
            for v in menu(n)[0]:
                activated(int(v))
    return writer('true',3000),load_value(buyer) if buyer!='split' else None


def late(post,n):
    masks,rng = menu(n)
    slate = [simple.START[0],simple.CHECK]+[simple.askbit(v,b) for b in (False,True) for v in masks]
    draws = post.draw(1024,rng)
    chance = pooled.displayed(draws,pooled.packed(slate)).mean(0)
    j = int(np.argmin(abs(chance-.5)))
    return slate[j],dict(index=j,p=float(chance[j]),offers=len(slate),
                         menu=digest(canonical(slate)),draws=digest(draws.tobytes()))


@torch.no_grad()
def choose(arm,tools,post,data,y):
    writer,policy = tools
    n = len(y)
    u,v = post.ordermass[2:]
    rev = n in (9,13) and min(u,v)*10>=u+v
    k = 2 if u>=v else 3
    mass = [sum(m for m,g in zip(post.masses,post.groups) if g[0]==k and g[1]==a) for a in (0,1)]
    sign = int(mass[1]>mass[0])
    obs = compose.measurements(k,sign,data,y)
    masks,_ = menu(n)
    x = features(torch.tensor(masks)[None])
    total = torch.zeros(1,79,2)
    count = torch.zeros(1)
    if obs:
        a = torch.tensor(obs,dtype=torch.float32)
        s = features(a[:,0].long())
        total[0] = torch.stack([(a[:,2,None]*s).sum(0),((a[:,1]*a[:,2])[:,None]*s).sum(0)],-1)
        count[0] = a[:,2].sum()
    values,p,base,after = describe(writer,total,count,x)
    if arm=='split':
        j,prob,merit = split(post,masks,rev)
        gain = None
    else:
        scores = predict(policy,values,arm)[0]
        j = int(scores.argmax())
        gain = float(scores[j])
        prob = float(p[0,j]) if not rev or k==3 else .0625
        if sign:
            prob = 1-prob
        merit = digest(scores.numpy().tobytes())
    return simple.askbit(masks[j],rev),dict(index=j,mask=int(masks[j]),reverse=rev,
                mode=k,sign=sign,conditional=float(prob),estimate=gain,merits=merit,
                writer_probability=float(p[0,j]),evidence=digest(canonical(obs)),
                proposals=[quantize(t[0,j]).tolist() for t in (base,*after)],
                menu=digest(masks.tobytes()),offers=len(masks))


def experiment(arm,tools,ask):
    x,y,events,forms = [],[],[],[]
    post = pooled.Posterior()
    for n in range(32):
        if n<2:
            w,info = simple.START[n],dict(opening=True)
        elif n<6:
            w,info = pooled.select_probe(post,x,y)
        elif n<16:
            w,info = choose(arm,tools,post,forms,y)
        else:
            w,info = late(post,n)
        forms.append(pooled.form(w))
        info['prefix'] = digest(canonical([x,y,w]))
        events.append(info)
        z = ask(w)
        post.update(forms[-1],z)
        x.append(w)
        y.append(z)
        info['mass'] = post.ordermass
    return dict(x=x,y=y,events=events,work=dict(rule_evaluations=64*pooled.N,
                late_cells=16*514*1024,early_options=2560,writer_rows=10*(1+2*256)))


def main(buyer):
    require(buyer in BUY,'policy')
    models,start = measure(setup,buyer)
    dest = ROOT/f'init-{buyer}.json'
    if not dest.exists():
        commit_once(dest,canonical(start)+b'\n')
    def unit(buyer,g,k):
        data,cost = measure(episode,lambda ask:experiment(buyer,models,ask),port(source(g,k),g))
        return dict(g=g,k=k,buyer=buyer,data=data,cost=cost)
    restart('tapes',buyer,unit)


if __name__=='__main__':
    main(sys.argv[1])
