"""Reconstruct recipient experiments and clean deployed heads. No buyer import."""
from .audit import require,partitions,expected,h
from .device import trial,goals,setup
import sys,json
from random import Random
from collections import Counter,defaultdict

def prior(w,layout,alias):
    # Oldest -> newest. On a miss insert newest, on a hit exchange with
    # next newer, including a hit to a partially filled bank.
    cells=[-1]*3
    for x in w:
        if layout[x//64]!=layout[w[-1]//64]:continue
        a=x%64 if alias else x
        y=a in cells
        if not y:cells=cells[1:]+[a]
        else:
            i=cells.index(a)
            j=min(2,i+1)
            cells[i],cells[j]=cells[j],cells[i]
    return int(y)

def inspect(r,keys):
    seed,kind,misled=r['seed'],r['kind'],r['misled']
    params=setup(seed,kind)[:2]
    inv=seed%2
    rng=Random(89001+seed)
    qs=goals(seed)
    for i in range(8):
        code=rng.sample(range(8,64),4)
        qs.append(tuple(64*i+code[j] for j in (0,1,2,0,1,3,0)))
    require(h(qs)==r['inputs'])
    def real(w):
        return prior(w,*params)^inv if misled else trial(w,*params,inv)
    truth=sum(real(w)<<i for i,w in enumerate(qs))
    require(truth==r['truth'] and len(r['logs'])==8)
    paid=[];hist=[]
    for i,entry in enumerate(r['logs']):
        c={k:v for k,v in entry.items() if k not in ('commit','y')}
        w=tuple(c['word'])
        require(entry['commit']==h([c,hist]) and c['available']==8-i)
        require(w not in dict(paid) and 1<len(w)<=10 and all(x%64<8 for x in w))
        y=real(w)
        require(y==entry['y'])
        paid.append((w,y))
        hist.append((c['id'],y))
    require(r['disproofs']==[int(misled),int(not misled)] or
            (r['disproofs'][int(misled)]==0 and r['disproofs'][int(not misled)]>0))
    post,old=r['after'],r['before']
    pol,ind=divmod(r['independent'],len(keys))
    require(pol==int(misled))
    refs={'intact':(post,0),'sham':(post,0),'restored':(post,0),'stack':(post,0),
          'wrong':(old,1),'cut':(post,1),'deleted':(-1,0),'independent':(ind,pol),
          'consistent':(ind,pol) if misled else (post,0)}
    require(set(refs)==set(r['cold'])==set(r['correct']))
    require(r['cold']['intact']==r['cold']['restored'])
    extra=Counter(cases=1,resets_events=sum(1+len(w) for w,_ in paid))
    for name,(idx,policy) in refs.items():
        def feature(w):return (prior if policy else expected)(w,*keys[idx])
        hits=Counter((feature(w),y) for w,y in paid)
        head=[int(hits[b,1]>hits[b,0]) for b in (0,1)]
        mask=sum(head[feature(w)]<<i for i,w in enumerate(qs))
        require([head,mask]==r['cold'][name][1:])
        d=mask^truth
        good=[128-(d&((1<<128)-1)).bit_count(),8-(d>>128).bit_count()]
        require(good==r['correct'][name])
        extra[name]+=good[0]
        extra[name+'_witness']+=good[1]
        extra[name+'_collapsed']+=int(head[0]==head[1])
        if name=='cut':
            common=r['cold']['intact'][1]
            fixed=sum(common[feature(w)]<<i for i,w in enumerate(qs))
            x=fixed^truth
            extra['cut_common_head']+=128-(x&((1<<128)-1)).bit_count()
            extra['cut_common_head_witness']+=8-(x>>128).bit_count()
    return extra

def report(rows):
    keys=[(p,b) for p in partitions() for b in range(1+int(max(p)<7))]
    expect=[(s,k,b) for s in range(301,333) for k in ('alias','evict') for b in (False,True)]
    require(expect==[(r['seed'],r['kind'],r['misled']) for r in rows])
    grouped=defaultdict(Counter)
    for r in rows:
        grouped[r['kind']+('_foil' if r['misled'] else '_sql')].update(inspect(r,keys))
    return grouped
if __name__=='__main__':
    with open(sys.argv[1]) as f:print(json.dumps(report(list(map(json.loads,f))),indent=1))
