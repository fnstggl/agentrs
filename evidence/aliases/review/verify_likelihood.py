"""Full trigger likelihood crosscheck with bit sets of partitions satisfying each clause."""
from functools import cache
from itertools import combinations
import json
from math import comb, factorial
from pathlib import Path
import sys
import numpy as np

if __package__:
    from . import verify_panel as p
else:
    import verify_panel as p

r=p.r
check=r.check
LAWS=['Keep','Clear','Subscribe','Share']
TRIPLES=[(a,b,c) for a,b in combinations(range(12),2) for c in range(12) if c not in (a,b)]
LOOKUP={t:k for k,t in enumerate(TRIPLES)}
KEEP=15
N=factorial(12)//factorial(4)//2**4


def ordered():
    # Least unused variable breaks clause-order symmetry. Within its triple,
    # enumerate the other two in increasing order and then the negative.
    @cache
    def expand(pool):
        if not pool:
            return np.empty((1,0),np.uint16)
        chunks=[]
        for pair in combinations(pool[1:],2):
            members=(pool[0],*pair)
            rest=expand(tuple(x for x in pool if x not in members))
            block=np.empty((3,len(rest),len(pool)//3),np.uint16)
            block[:,:,1:]=rest
            for j,c in enumerate(members):
                term=tuple(a for a in members if a!=c)+(c,)
                block[j,:,0]=LOOKUP[term]
            chunks.append(block.reshape(-1,block.shape[-1]))
        return np.concatenate(chunks)
    rules=expand(tuple(range(12)))
    check(rules.shape==(N,4),'partitions')
    return rules


class Space:
    def __init__(self):
        self.rules=ordered()
        # Each clause appears in N*4/660 distinct partitions. Bit i denotes
        # partition i. These inverted lists let a context select an exact union.
        masks=np.zeros((len(TRIPLES),N//8),np.uint8)
        byte=np.arange(N,dtype=np.int32)//8
        bit=np.left_shift(np.uint8(1),np.arange(N,dtype=np.uint8)%8)
        for k in self.rules.T:
            np.bitwise_or.at(masks,(k,byte),bit)
        self.bits=[int.from_bytes(row,'little') for row in masks]
        check(set(x.bit_count() for x in self.bits)=={4*N//660},'clause multiplicity')
        rng=np.random.default_rng(17411)
        self.blind=np.stack([rng.permutation(12) for _ in range(1024)]).reshape(1024,4,3)
        self.single=int(rng.integers(1024))
        self.full=(1<<N)-1

    @cache
    def fires(self,x):
        accept=0
        for d,(a,b,c) in enumerate(TRIPLES):
            if x & (1<<a) and x & (1<<b) and x & (1<<c)==0:
                accept |= self.bits[d]
        return accept

    @cache
    def sample(self,x,law):
        a,b,c=self.blind[512*law:512*(law+1)].transpose(2,0,1)
        return np.any((x&(1<<a)!=0)&(x&(1<<b)!=0)&(x&(1<<c)==0),axis=1).astype(np.uint8)

    def random_model(self,idx):
        if idx<4:
            return [LAWS[idx],[] if idx<2 else None]
        return [LAWS[2+(idx-4)//512],self.blind[idx-4].tolist()]

    def first(self,law,err,n):
        lo,hi=int(err.min()),int(err.max())
        q=lo if lo<=n-hi else hi
        winner=self.rules[np.argmax(err==q)]
        return [law,sorted(list(TRIPLES[j]) for j in winner)]


def firing_table(w):
    m=sum(len(t)==3 for t in w)
    return [[p.terminal(k,w,((selection>>j)&1 for j in range(m)))
             for selection in range(1<<m)] for k in LAWS]


def predict(bits,mask,full):
    if len(mask)==0:
        return full if bits[0] else 0
    lower=predict(bits[::2],mask[1:],full)
    upper=predict(bits[1::2],mask[1:],full)
    return lower^((lower^upper)&mask[0])


def group(n,err,small):
    units=[2*N,N,1,1]
    weights=[KEEP**(n-e) for e in range(n+1)]
    hist=[]
    best=[]
    for kind,v in enumerate((int(small[0]),int(small[1]),*err)):
        if kind<2:
            arr=[int(i==v) for i in range(n+1)]
        else:
            arr=np.bincount(v,minlength=n+1).tolist()
        best.append(min(min(i,n-i) for i,freq in enumerate(arr) if freq))
        hist.append([units[kind]*sum(x*y for x,y in zip(z,arr,strict=True))
                     for z in (weights,reversed(weights))])
    return hist,best


def price(info):
    a,b=info['work']
    for item,draws,goals in ((a,512,64),(b,2048,192)):
        n=item['offers']
        check(item==dict(offers=n,draws=draws,simulated=goals,utility_cells=draws*n,
                         covariance_words=n*(draws//64)*goals,labels=draws*goals),'probe work')
    check(a['offers']>b['offers']>=128 and b['offers']<=128+info['charged_forms'] and
          info['est_probability']*2048 in range(2049) and 0<=info['est_gain']<=.25,
          'probe envelope')


def offer(forms,n):
    rng=np.random.default_rng(5112133+n)
    menu=[]
    ids=[]
    for j,(code,_) in enumerate(forms):
        length=code[2]
        total={0:1,1:4096 if not any(code[:2]) else 160,2:192,3:96,4:128}[length]
        if total==4096:
            rows=np.arange(total)[:,None]
        else:
            rows=rng.integers(4096,size=(total,length))
            if length>1:
                rows[:total//8,1]=rows[:total//8,0]
                rows[total//8:total//4,1]=4095-rows[total//8:total//4,0]
        menu.extend(code+row+[0]*(4-length) for row in rows.tolist())
        ids.extend([j]*total)
    return menu,ids,r.sha(menu)


def verify_offer(word,event,forms,args):
    q=event['offer_index']
    menu,ids,digest=args
    check(0<=q<len(menu)==event['work'][0]['offers'] and ids[q]==event['form']
          and event['charged_forms']==len(forms) and digest==event['menu'] and
          menu[q]==event['code'],'ordered probe family')
    code,w=forms[ids[q]]
    rendered=[[d,-1-s] if s<0 else [d,s,0 if u<0 else menu[q][5+u]] for d,s,u in w]+[[0]]
    check(rendered==word,'chosen word')
    price(event)


def verify_forms(forms):
    for signature,path in forms:
        w=[[d,-1-s] if s<0 else [d,s,0] for d,s,_ in path]+[[0]]
        r.encode(w,5)
        slots=[j for d,s,j in path if s>=0]
        active=[j for j in slots if j>=0]
        check(sorted(active)==list(range(signature[2])),'signature slots')
        expected=[p.terminal(k,w,[False]*len(slots)) for k in LAWS[:2]]+[len(active)]
        for law in LAWS[2:]:
            truth=0
            for i in range(2**len(active)):
                truth += p.terminal(law,w,[int(j>=0 and (i>>j)&1) for j in slots])<<i
            expected.append(truth)
        check(expected==signature,'truth table')


def table_step(bank,word,y,err,small):
    tables=firing_table(word)
    settings=[op[2] for op in word if len(op)==3]
    masks=[bank.fires(x) for x in settings]
    for i,t in enumerate(tables):
        small[i]+=y^t[0 if i<2 else -1]
        if i<2:
            continue
        h=i-2
        predictions=predict(t,masks,bank.full)
        if y:
            predictions^=bank.full
        if predictions==bank.full:
            err[h]+=1
        elif predictions:
            err[h]+=np.unpackbits(np.frombuffer(predictions.to_bytes(N//8,'little'),np.uint8),
                                  bitorder='little')
        ids=np.zeros(512,np.uint8)
        for j,x in enumerate(settings):
            ids+=bank.sample(x,h)<<j
        small[4+h*512:4+(h+1)*512]+=np.asarray(t,np.uint8)[ids]^y


def verify_choices(bank,fit,n,mass,minimum,err,small):
    work=fit['work']
    check(work['posterior_mass']==mass and work['minima']==minimum,'posterior or minima')
    label=minimum.index(min(minimum))
    choice=([LAWS[label],[]] if label<2 else bank.first(LAWS[label],err[label-2],n))
    check(choice==fit['models']['profile'] and work['profile']==min(minimum),'profile choice')
    mistakes=np.minimum(small,n-small)
    selected=dict(snapshot=0,library=int(mistakes[:4].argmin()),single=bank.single+4,
                  random=int(mistakes.argmin()))
    check(all(fit['models'][arm]==bank.random_model(i) for arm,i in selected.items()),'blind choice')
    audit=dict(tried=1028,best=int(mistakes.min()),errors={a:int(small[i]) for a,i in selected.items()})
    check(work['blind']==audit,'blind errors')


def run(folder,buyers=p.BUYERS):
    forms=json.loads((folder/'shapes.json').read_text())['forms']
    verify_forms(forms)
    menus={n:offer(forms,n) for n in range(2,32)} if 'pooled' in buyers else {}
    bank=Space()
    stats={}
    for buyer in buyers:
        tapes=p.read(folder,'tapes',buyer)
        fits=p.read(folder,'repaired',buyer)
        records=[]
        discrepancy=0.
        for entry,out in zip(tapes,fits,strict=True):
            data=entry['data']
            err=np.zeros((2,N),np.uint8)
            small=np.zeros(1028,np.uint8)
            for n,(w,y) in enumerate(zip(data['x'],data['y'],strict=True)):
                if buyer=='committee':
                    hist,_=group(n,err,small)
                    order=[*np.array(hist[:2],dtype=object).T.ravel(),*hist[2],*hist[3]]
                    gap=max(abs(a/sum(order)-b) for a,b in zip(order,data['events'][n]['p'],strict=True))
                    discrepancy=max(discrepancy,gap)
                    check(gap<2e-9,'committee prior weights')
                table_step(bank,w,y,err,small)
                if buyer=='pooled' or n in (15,31):
                    hist,best=group(n+1,err,small)
                    mass=list(map(sum,hist))
                    if buyer=='pooled':
                        saved=data['events'][n]
                        check(saved['mode_mass']==mass and sum(mass)==saved['evidence'],'sequential prior')
                        if n>=2:
                            verify_offer(w,saved,forms,menus[n])
                        else:
                            check(saved['opening'] and saved['code']==[n,n,0,n,n,0,0,0,0],'opening')
                    if n in (15,31):
                        cap=out['caps'][str(n+1)]
                        verify_choices(bank,cap,n+1,mass,best,err,small)
                        records.append([mass,best,cap['models']['profile'],cap['work']['blind']])
        stats[buyer]=dict(fits=len(records),measurements=32*len(tapes),largest_mass_gap=discrepancy,
                          choices=r.sha(records))
    return dict(rules=N,clauses=len(TRIPLES),forms=len(forms),summary=stats)


if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('aliases')
    print(r.canonical(run(root,sys.argv[2:] or p.BUYERS)).decode())
