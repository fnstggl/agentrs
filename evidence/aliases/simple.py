"""Fixed, restricted active and random library screens. No host import."""
from itertools import combinations, product
from random import Random
from functools import lru_cache
import numpy as np

DYNAMIC = ('Subscribe','Share')
LIBRARY = [['Keep',[]],['Clear',[]],['Subscribe',None],['Share',None]]
START = [[[0]],[[1,1],[1]]]
CHECK = [[0,1],[1,0,0],[1]]


def askbit(x,reverse):
    if reverse:
        return [[1,0,int(x)],[1,1],[0]]
    return [[1,0,int(x)],[0,1],[1]]


def fixed(ask):
    r = Random(430)
    settings = r.sample([x for x in range(4096) if x.bit_count()==6],14)
    x = START + [CHECK,CHECK] + [askbit(s,rev) for s in settings for rev in (False,True)]
    return dict(x=x,y=list(map(ask,x)),events=[],work={'settings_drawn':14})


def partitions(pool):
    if not pool:
        yield []
        return
    for i,j in combinations(pool[1:],2):
        for rest in partitions([t for t in pool[1:] if t!=i and t!=j]):
            yield [(pool[0],i,j)]+rest


@lru_cache(maxsize=1)
def space():
    terms = {}
    def choices(p):
        return [terms.setdefault(tuple(z for z in p if z!=c)+(c,),len(terms)) for c in p]
    bases = np.array([[choices(p) for p in row] for row in partitions(list(range(12)))],np.int16)
    polar = list(product(range(3),repeat=4))
    rules = bases[:,np.arange(4),polar].reshape(-1,4).copy()
    terms = np.array(list(terms),np.int16)
    allx = np.arange(4096)[:,None]
    a,b,c = terms.T
    truth = (((allx>>a)&(allx>>b)&~(allx>>c))&1).astype('uint8')
    if rules.shape!=(1247400,4) or len(terms)!=660:
        raise ValueError('coverage')
    return terms,rules,truth


def active(ask):
    # Errors for base sign. Controls 0,1 correspond to Keep+Flip and Clear.
    terms,rules,truth = space()
    rng = np.random.default_rng(254178)
    n = len(rules)
    ex = np.zeros((2,n),np.uint8)
    control = np.zeros(2,np.int16)
    x,y,events = [],[],[]
    menu = np.arange(1,4095)
    count = 1024
    for step in range(32):
        likelihood = np.power(1./15,np.arange(step+1))
        # Group posterior by law and display sign. Keep and Flip are two
        # separate prior atoms. Each of Clear, Subscribe, Share splits in half.
        masses = [likelihood[control]*[1.,.5],likelihood[step-control]*[1.,.5]]
        cumulative = []
        for err in ex:
            for table in (likelihood,likelihood[::-1]):
                cdf = table.take(err).cumsum()
                cumulative.append(cdf)
                masses.append([cdf[-1]/(2*n)])
        p = np.concatenate(masses)
        p /= p.sum()
        if step<2:
            word = START[step]
            q = p[[2,3,5,7]].sum()
            if step:
                q = 1-q
        else:
            draw = rng.choice(8,count,p=p)
            idx = np.zeros(count,np.int32)
            for pos,cdf in enumerate(cumulative,4):
                chosen = np.flatnonzero(draw==pos)
                idx[chosen] = cdf.searchsorted(cdf[-1]*rng.random(len(chosen)),side='right')
            neg = np.array([0,0,1,1,0,1,0,1],bool)[draw]
            options = rng.choice(menu,size=256,replace=False)
            hit = truth[options[:,None],rules[idx,0]]
            for j in (1,2,3):
                hit |= truth[options[:,None],rules[idx,j]]
            member = ((hit & (draw>=4)) ^ neg).mean(1)
            reverse = ((hit & (draw>=6)) ^ neg).mean(1)
            preds = np.r_[neg.mean(),((~np.isin(draw,[1,3]))^neg).mean(),member,reverse]
            pick = int(np.argmin(np.abs(preds-.5)))
            q = preds[pick]
            word = (START[0] if pick==0 else CHECK if pick==1 else
                    askbit(options[(pick-2)%256],pick>=258))
        events.append(dict(p=p.tolist(),clean=float(q),measured=float(1/16+7*q/8)))
        reply = ask(word)
        x.append(word)
        y.append(reply)
        if word in START or word==CHECK:
            base = int(word!=START[0])
            ex += base^reply
            control += np.array([base,int(word==START[1])])^reply
        else:
            fire = truth[word[0][2]]
            raw = fire.take(rules[:,0])
            for j in (1,2,3):
                raw |= fire.take(rules[:,j])
            control += reply
            ex[0] += reply if word[1][0] else (raw^reply)
            ex[1] += raw^reply
    return dict(x=x,y=y,events=events,work=dict(full_pairs=n*32,committee=count,
                                              questions=(2+512)*30))


def table(k,w):
    # Record membership bits as a truth table over the Copy positions.
    outs = []
    for mask in range(1<<sum(len(row)==3 for row in w)):
        marks = [0]*4
        fan = [1<<i for i in range(4)]
        for op in w[:-1]:
            i = op[0]
            if len(op)==2:
                for j in range(4):
                    if (fan[i]>>j)&1:
                        marks[j] = op[1]
                    if k=='Subscribe' and j!=i:
                        fan[j] &= ~(1<<i)
            elif k!='Clear':
                j = op[1]
                marks[i] = marks[j]
                fan = [v & ~(1<<i) for v in fan]
                fan[i] = 1<<i if k=="Share" else fan[i] | (1<<i)
                if mask&1:
                    if k=='Subscribe':
                        fan[j] |= 1<<i
                    elif k=='Share':
                        fan[i] = fan[j]
                        fan = [v|(1<<i) if v&(1<<j) else v for v in fan]
                mask >>= 1
        outs.append(marks[w[-1][0]])
    return np.array(outs,'uint8')


def responses(kind,words,rules):
    # (rules, readings), used for the blind random and library fits
    a,b,c = rules.transpose(2,0,1)
    out = []
    for word in words:
        ix = np.zeros(len(a),'uint8')
        for op in reversed(word[:-1]):
            if len(op)==3:
                v = op[2]
                flag = ((v>>a)&(v>>b)&~(v>>c))&1
                ix = (ix<<1) | flag.any(1)
        out.append(table(kind,word)[ix])
    return np.stack(out,1)


def blind(x,y):
    rng = np.random.default_rng(17411)
    random = np.array([rng.permutation(12) for _ in range(1024)]).reshape(-1,4,3)
    preds = [np.array([table(k,w)[0 if rule==[] else -1] for w in x]) for k,rule in LIBRARY]
    for i,k in enumerate(DYNAMIC):
        preds.extend(responses(k,x,random[512*i:512*(i+1)]))
    err = (np.array(preds)!=y).sum(1)
    mistakes = np.minimum(err,len(y)-err)
    def choice(i):
        if i<4:
            return LIBRARY[i]
        return [DYNAMIC[(i-4)//512],random[i-4].tolist()]
    single = 4+int(rng.integers(1024))
    ids = dict(snapshot=0,library=int(np.argmin(mistakes[:4])),single=single,
               random=int(np.argmin(mistakes)))
    return {k:choice(j) for k,j in ids.items()},dict(tried=len(err),best=int(mistakes.min()),
                                                    errors={k:int(err[j]) for k,j in ids.items()})
