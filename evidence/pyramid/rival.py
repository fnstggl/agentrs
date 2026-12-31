"""Conventional constructive inference for the directed four-frame protocol."""
from collections import Counter
from functools import lru_cache
from itertools import combinations
from math import comb
from random import Random
import numpy as np

WIRES=tuple(range(27))
OPEN=[[[0]*27 for _ in range(4)],[[i]*27 for i in range(1,5)]]


def require(ok,text):
    if not ok:
        raise ValueError(text)


def classified():
    x=[[3]*27 for _ in range(4)]
    x[0][0],x[1][0]=2,4
    for j in (2,3):
        x[j][0],x[j][j-1]=0,6
    return x


def filler(n):
    rng=Random(543209+n)
    return [[rng.randrange(8) for _ in WIRES] for _ in range(4)]


def tap_test(n):
    rows=filler(n)
    for j in range(4):
        bit=4*(n-3)+j
        if bit>=5:
            break
        group=[i for i in range(1,27) if i>>bit&1]
        rows[j]=[0]*27
        for v in range(26):
            rows[j][group[v%len(group)]]+=1
    return rows


def encode(tests,carry):
    # A test is (amplitude, negative wire, one or two positive wires).
    past=[0]*27
    out=[]
    for test in tests+[None]*(4-len(tests)):
        vector=[0]*27
        if test is not None:
            scale,reference,positives=test
            vector[reference]=-scale
            for i in positives:
                vector[i]=scale
        word=[3+v-u for v,u in zip(vector,past)]
        require(min(word)>=0 and max(word)<=7,'crossing blocked')
        out.append(word)
        if carry:
            past=vector
    return out


def decode(answer,carry):
    residual=0
    measured=[]
    for bit in answer:
        residual=(residual if carry else 0)+bit-3
        require(residual in (-1,0),'comparison result')
        measured.append(residual==0)
    return measured


def ways(n,m,r):
    # n untested singles, m disjoint pairs testing OR true, r remaining members.
    if min(n,m)<0 or not m<=r<=n+2*m:
        return 0
    return sum(comb(m,t)*2**(m-t)*comb(n,r-m-t)
               for t in range(m+1) if 0<=r-m-t<=n)


class Star:
    def __init__(self,items):
        self.anchor=min(items)
        self.yes={self.anchor}
        self.no=set()
        self.pending=[]
        self.pool=set(items)-self.yes

    def tidy(self):
        m,n,r=len(self.pending),len(self.pool),9-len(self.yes)
        if not m<=r<=n+2*m:
            return False
        if r==m:
            self.no.update(self.pool)
            self.pool.clear()
        if r==n+2*m:
            self.yes.update(self.pool)
            self.pool.clear()
            for a,b in self.pending:
                self.yes.update((a,b))
            self.pending.clear()
        return True

    def receive(self,tests,answers):
        for (_,a,targets),value in zip(tests,answers):
            require(a==self.anchor,'anchor')
            if len(targets)==1:
                i=targets[0]
                if i in self.pool:
                    self.pool.remove(i)
                elif i in self.yes|self.no:
                    if (i in self.yes)!=value:
                        return False
                    continue
                else:
                    pair=next(z for z in self.pending if i in z)
                    self.pending.remove(pair)
                    other=sum(pair)-i
                    (self.pool if value else self.yes).add(other)
                (self.yes if value else self.no).add(i)
            else:
                self.pool.difference_update(targets)
                if value:
                    self.pending.append(targets)
                else:
                    self.no.update(targets)
        return self.tidy()

    def ask(self,spent,first):
        items=sorted(self.pool)
        pairs=list(self.pending)
        n,m,r=len(items),len(pairs),9-len(self.yes)
        count=ways(n,m,r)
        # Each unresolved wire can always be finished with a singleton.
        # Even when a pooled OR adds no direct labels, reserve that capacity.
        extra=max(0,32-spent-n-2*m) if first else 0
        options=[]
        while len(options)<4 and (items or pairs):
            candidate=[]
            if items:
                candidate.append((abs(count-2*ways(n-1,m,r-1)),1))
            if len(items)>=2 and extra>0:
                candidate.append((abs(count-2*ways(n-2,m,r)),2))
            if pairs:
                candidate.append((abs(count-2*ways(n+1,m-1,r-1)),0))
            which=min(candidate)[1]
            if which==0:
                target=(pairs.pop(0)[0],)
            else:
                target=tuple(items[:which])
                del items[:which]
                extra-=which-1
            options.append((3,self.anchor,target))
        if len(options)<4:
            used={i for _,_,group in options for i in group}
            for group in self.pending:
                if len(options)>=4:
                    break
                if group[0] in used:
                    options.append((3,self.anchor,(group[1],)))
        return options

    def done(self):
        return len(self.yes)==9


def partitions(items):
    if not items:
        yield ()
        return
    for b,c in combinations(items[1:],2):
        for rest in partitions([j for j in items[1:] if j!=b and j!=c]):
            yield ((items[0],b,c),)+rest


@lru_cache(1)
def catalog():
    positions=list(range(9))
    layouts=np.asarray(list(partitions(positions)),dtype=np.int16)
    require(layouts.shape==(280,3,3),'layout count')
    family=[(a,(b,)) for a,b in combinations(positions,2)]
    family.extend((a,(b,c)) for a in positions
                  for b,c in combinations([i for i in positions if i!=a],2))
    special=np.empty((280,9),np.int16)
    for k,row in enumerate(layouts):
        for group,members in enumerate(row):
            special[k,members]=group
    outcomes=np.stack([np.any(special[:,t]==special[:,a,None],axis=1) for a,t in family],1)
    return layouts,family,outcomes


def lower_menu(alive,direct,bill):
    _,tests,observed=catalog()
    if direct:
        partial=observed[alive,:36]
        useful=np.flatnonzero((partial!=partial[0]).any(axis=0))
        anchor=tests[useful[0]][0]
        return [int(t) for t in useful if tests[t][0]==anchor][:4]
    # Greedy entropy surrogate. Separate as many unresolved hypothesis
    # pairs as possible by the joint response to all four paid frames.
    matrix=observed[alive]
    bill['test_cells']+=matrix.size
    cells=np.zeros(len(matrix),dtype=np.int8)
    menu=[]
    for j in range(4):
        gain=np.zeros(matrix.shape[1],np.int64)
        for c in np.unique(cells):
            block=matrix[cells==c]
            n=block.sum(axis=0)
            gain+=n*(len(block)-n)
        best=int(np.argmax(gain))
        if not gain[best]:
            break
        menu.append(best)
        cells=2*cells+matrix[:,best]
    return menu


def fine_plan(sets,groups,direct,bill):
    _,tests,_=catalog()
    menus={g:lower_menu(sets[g],direct,bill) for g in range(3) if len(sets[g])>1}
    options=[]
    indices=[]
    for _ in range(4):
        if not menus:
            break
        score=lambda k:len(sets[k])/2**sum(1 for i,_ in indices if i==k)
        g=min(menus) if direct else max(menus,key=score)
        j=menus[g].pop(0)
        if not menus[g]:
            del menus[g]
        a,b=tests[j]
        options.append((1,groups[g][a],tuple(groups[g][i] for i in b)))
        indices.append((g,j))
    return options,indices


def reconstruct(x,y):
    n=len(x)
    require(n==len(y) and 2<=n<=32 and x[:2]==OPEN,'opening')
    bill=Counter(orders=n,settings=108*n,replies=4*n,actions=38*n)
    sign=y[0][0]
    require(sign in (0,7),'display')
    responses=[[7-v if sign else v for v in row] for row in y]
    require(responses[:2]==[[0]*4,[1,2,3,4]],'constant answers')
    if n==2:
        return classified(),None,None,bill
    require(x[2]==classified(),'directed acquisition required')
    flag=responses[2][:2]
    if flag==[3,3]:
        if n<5:
            return tap_test(n),None,None,bill
        code=responses[3]+responses[4][:1]
        tap=sum(b<<i for i,b in enumerate(code))
        require(1<=tap<27,'tap code')
        return filler(n),{'kind':'tap','tap':tap},None,bill
    require(flag in ([2,4],[2,3]),'transition')
    carry=flag==[2,4]
    first=Star(WIRES)
    answer=decode(responses[2][2:],carry)
    pre=[(3,0,(1,)),(3,0,(2,))]
    # On the second cumulative plateau both candidates must match.
    count=1 if carry and not answer[0] else 2
    first.receive(pre[:count],answer[:count])
    j=3
    saw_no=not all(answer)
    stars=[first]
    for round_ in (0,1):
        if round_:
            stars.append(Star(first.no))
        active=stars[-1]
        spent=0
        while not active.done():
            tests=active.ask(spent,round_==0)
            require(len(tests)>0,'unfinished star')
            confirm=round_==1 and not saw_no
            if confirm:
                # No earlier observed miss can exclude the flat instrument.
                tests=tests[:3]+[(3,first.anchor,(max(first.no),))]
            request=encode(tests,carry)
            if n==j:
                return request,None,None,bill
            require(x[j]==request,'coarse order')
            flags=decode(responses[j],carry)
            saw_no|=not all(flags)
            if confirm and flags[len(tests)-1]:
                require(not carry,'flat transition')
                return filler(n),{'kind':'flat'},None,bill
            if confirm:
                tests.pop()
            if not active.receive(tests,flags):
                require(not carry and not saw_no,'impossible membership')
                return filler(n),{'kind':'flat'},None,bill
            j+=1
            spent+=4
            bill['coarse_batches']+=1
            bill['coarse_tests']+=len(tests)+int(confirm)
            bill['or_tests']+=sum(len(test[2])==2 for test in tests)
    groups=[sorted(first.yes),sorted(stars[1].yes),sorted(stars[1].no)]
    require(sorted(sum(groups,[]))==list(WIRES),'upper partition')
    sets=[np.arange(280) for _ in groups]
    _,_,observed=catalog()
    while any(len(a)>1 for a in sets):
        tests,slots=fine_plan(sets,groups,j>=20,bill)
        request=encode(tests,carry)
        if n==j:
            break
        require(x[j]==request,'fine order')
        flags=decode(responses[j],carry)
        for (g,t),hit in zip(slots,flags):
            u=sets[g]
            sets[g]=u[observed[u,t]==hit]
            require(len(sets[g]),'no surviving lower tree')
        j+=1
        bill['fine_batches']+=1
        bill['fine_tests']+=len(tests)
    else:
        request=filler(n)
    res={'kind':'carry' if carry else 'drop'}
    bill['compatible']=int(np.prod([len(q) for q in sets]))
    bill['earliest_exact']=j if bill['compatible']==1 else 0
    return request,res,(groups,sets),bill


def choose(x,y):
    return reconstruct(x,y)[0]


def project(groups,sets,carry,bill):
    layouts=catalog()[0]
    parts=[np.array(group)[layouts[ids]] for group,ids in zip(groups,sets)]
    counts=[len(a) for a in parts]
    if counts==[1]*3:
        return [int(i) for a in parts for i in a[0].ravel()]
    rng=np.random.default_rng(711804)
    # Uniform independent and clipped random-walk recordings from the public law.
    raw=rng.integers(0,8,size=(192,12,27),dtype=np.int16)
    for j in range(1,12):
        raw[96:,j]=np.clip(raw[96:,j-1]+rng.integers(-1,2,size=(96,27)),0,7)
    if carry:
        raw=raw.cumsum(axis=1,dtype=np.int16)
    raw=raw.reshape(-1,27).T
    population=int(np.prod(counts))
    maximum=3072
    if population<=maximum:
        ids=np.arange(population)
    else:
        ids=rng.choice(population,size=maximum,replace=False)
    indices=np.unravel_index(ids,counts)
    # Evaluate the nine-wire units once per surviving local partition.
    partial=np.zeros((len(ids),raw.shape[1]),np.int16)
    for a,idx in zip(parts,indices):
        stage=raw[a].sum(axis=2,dtype=np.int16)//3
        partial+=(stage.sum(axis=1,dtype=np.int16)//3)[idx]
    partial//=3
    if carry:
        frame=partial.reshape(len(ids),-1,12)
        frame[:,:,1:]=np.diff(frame,axis=2)
    frequency=np.stack([(partial==v).sum(axis=0) for v in range(8)])
    # Chunk gathers to keep temporary arrays small.
    utility=np.empty(len(ids),np.int64)
    for k in range(0,len(ids),128):
        z=partial[k:k+128]
        utility[k:k+len(z)]=frequency[z,np.arange(z.shape[1])].sum(axis=1)
    best=int(np.argmax(utility))
    bill.update(projection_models=len(ids),synthetic_frames=raw.shape[1],
                unit_evaluations=sum(counts)*raw.shape[1],model_frames=len(ids)*raw.shape[1])
    return [int(v) for a,idx in zip(parts,indices) for v in a[idx[best]].ravel()]


def simulate(result,word):
    vals=[0]*27
    prev=0
    outputs=[]
    for frame in word:
        if result['kind'] in ('flat','tap'):
            extra=frame[result.get('tap',0)]-frame[0]
            outputs.append((sum(frame)+extra)//27)
            continue
        if result['kind']=='carry':
            vals=[a+b for a,b in zip(vals,frame)]
        else:
            vals=frame
            prev=0
        layer=[vals[k] for k in result['order']]
        for _ in range(3):
            layer=[sum(layer[j:j+3])//3 for j in range(0,len(layer),3)]
        outputs.append(layer[0]-prev)
        prev=layer[0]
    return outputs


def solve(x,y):
    _,result,data,bill=reconstruct(x,y)
    require(result is not None,'fit is available after coarse reconstruction')
    if data:
        result['order']=project(*data,result['kind']=='carry',bill)
    else:
        bill['compatible']=1
    flipped=y[0][0]==7
    for question,answer in zip(x,y,strict=True):
        raw=simulate(result,question)
        require([7-z if flipped else z for z in raw]==answer,'inconsistent proposal')
    bill['verified_frames']=4*len(x)
    return dict(result,work=dict(bill))
