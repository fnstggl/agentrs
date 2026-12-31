"""Independent likelihood, prediction and decision reconstruction for joint programs."""
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from collections import Counter
import gzip
import json
import sys
import numpy as np

if __package__:
    from .practice_check import CLASSES,digest,require
else:
    from practice_check import CLASSES,digest,require

BUYERS=('blind','coverage','info','challenge')
LAWS=('Plain','Reverse','Rewire','Mesh','Stop')
HEADS=np.array([(20-f,m) if b else (f,20-m)
       for b,f,m in product(range(2),(1,3,5),(1,3,5))],float)/20
MASKS=[x for group in CLASSES for x in product(group,repeat=5)]+[(15,)*5]
WIDTH=len(MASKS)
ENDS=np.cumsum([0]+[len(g)**5 for g in CLASSES]+[1])
BASE=WIDTH-2
BINDING=Random(514302).sample(range(BASE),BASE)
RANDOM=Random(514301).sample(range(6),6)[:2]
ARMS=('live','early','shuffled','uniform','untrained_proposal','untrained_ranking',
      'full','random','random_binding','pooled','direct')
INTERVENTIONS=('cut','restore','sham')
SUBJECT=('late','early','late_shuffled','uniform')
DICTIONARIES=np.array([sum(m<<(4*i) for i,m in enumerate(a)) for a in MASKS])
ROUTE=(0,2,3,1)


def synthetic():
    gen=Random(418866)
    words=[]
    for step in range(2048):
        n=gen.randrange(3,7)+(4 if step>=1024 else 0)
        selected=gen.sample(range(4),gen.randrange(3))
        w=[2*i+gen.getrandbits(1) for i in selected]
        while len(w)<n:
            k=gen.randrange(5)
            i,j=gen.sample(range(4),2)
            w.append(8+k*16+i*4+j)
        gen.shuffle(w)
        words.append(w)
    return words


def check_word(w,cap=6):
    require(type(w)==list and len(w)<=cap and all(type(v)==int and 0<=v<88 and
            (v<8 or (v-8)//4%4!=v%4) for v in w),'design')


@lru_cache(maxsize=8192)
def accepted(w):
    # Simultaneous assignments yield conjunctions of required local bits.
    fixed=[{},{}]
    edges=[]
    ok=[True,True]
    for t in w:
        if t<8:
            i,b=divmod(t,2)
            for j in range(2):
                p=ROUTE[i] if b and j else i
                if fixed[j].setdefault(p,b)!=b:ok[j]=False
        else:
            k,p=divmod(t-8,16)
            edges.append((4*k,*divmod(p,4)))
    z=np.zeros(WIDTH,bool)
    if ok[0]:
        req=set()
        for assign in product(range(2),repeat=4):
            if all(assign[i]==b for i,b in fixed[0].items()):
                m=0
                for off,u,v in edges:m|=1<<(off+2*assign[u]+assign[v])
                req.add(m)
        for bits in req:z|=(DICTIONARIES&bits)==bits
    z[-1]=ok[1]
    return z


def matrix(words):
    return np.array([accepted(tuple(sorted(w))) for w in words])


def prior(profile):
    result=[]
    for atom,group in zip(profile,CLASSES):
        n=len(group)**5
        result.extend([.4*atom/n]*n)
    result[-1]+=.4
    result.append(.2)
    require(abs(sum(result)-1)<1.e-11,'weights')
    return np.array(result)


def counts(z,y):
    # Four exponents for the two-by-two measurement table per structure.
    k=z.sum(0)
    ones=np.array(y,dtype=int)@z
    p,q=HEADS.T
    one=sum(y)
    return (q**ones[:,None]*(1-q)**(k-ones)[:,None]*
            p**(one-ones)[:,None]*(1-p)**(len(y)-k-one+ones)[:,None])


def groups(weights):
    return np.array([float(weights[i:j].sum()) for i,j in zip(ENDS,ENDS[1:])])


def pair(mass):
    return np.argsort(-np.round(mass[:6],13),kind='stable')[:2].tolist()


def members(name,p):
    if name in ('pooled','full'):return np.arange(WIDTH)
    binding=sorted(k for group in p for k in range(ENDS[group],ENDS[group+1]))
    if name=='random_binding':
        binding=sorted(BINDING[:len(binding)])
    return np.asarray(binding+[BASE,BASE+1])


def ranking(F,z,y,priors):
    likelihood=counts(z,y)
    evidence=likelihood.sum(1)
    head=(likelihood@HEADS)/evidence[:,None]
    w=priors*evidence[:,None]
    w/=w.sum(axis=0)
    delta=head[:,1]-head[:,0]
    mu=(head[:,0]@w)+F@(delta[:,None]*w)
    # Integrate square errors within candidate bins. Reuse the shared
    # first and second moments for all four concurrent posterior fits.
    sum_one=F.T@mu/len(F)
    scale=F.mean(0)
    risk=((mu*mu).mean(0)-2*head[:,0,None]*mu.mean(0)+(head[:,0]**2)[:,None]
          +((head[:,1]**2-head[:,0]**2)*scale)[:,None]-2*delta[:,None]*sum_one)
    return head,w,mu,risk


def decisions(x,y,priors,F):
    z=matrix(x)
    profile=np.column_stack([prior(priors[j]) for j in SUBJECT])
    head,w,mu,risk=ranking(F,z,y,profile)
    result={}
    for tag in ARMS:
        t={'early':1,'shuffled':2,'uniform':3}.get(tag,0)
        nom=3 if tag=='untrained_proposal' else t
        rank=3 if tag=='untrained_ranking' else t
        mass=groups(w[:,nom])
        proposed=RANDOM if tag=='random' else pair(mass)
        bank=members(tag,proposed)
        value=-w[:,rank] if tag=='direct' else risk[:,rank]
        winner=int(bank[np.argmin(np.round(value[bank],12))])
        predicted=head[winner,F[:,winner].astype(int)]
        direct=float(np.square(predicted-mu[:,rank]).mean())
        require(abs(direct-risk[winner,rank])<1.e-11,'direct risk')
        result[tag]=dict(bank=WIDTH,goals=len(F),index=winner,prior=SUBJECT[t],
              count=len(bank),membership=sha256(bank.astype(np.int64).tobytes()).hexdigest(),masses=mass.tolist(),
              rank_masses=groups(w[:,rank]).tolist(),pair=proposed,
              p_selected=float(w[winner,rank]),risk=direct,
              winning_head=head[winner].tolist(),base=profile[-2:,t].tolist())
    return result


def prequential(x,y,prior_profile):
    # Cold histogram from each prefix. Access the current design for
    # prediction and use no later designs or replies in this calculation.
    start=prior(prior_profile)
    z=[]
    out=[]
    for j,word in enumerate(x):
        before=counts(np.array(z).reshape(-1,WIDTH).astype(int),y[:j])
        weight=start[:,None]*before
        weight/=weight.sum()
        at=accepted(tuple(sorted(word)))
        p=float((weight*HEADS.T[at.astype(int)]).sum())
        out.append((p,pair(groups(weight.sum(1)))))
        z.append(at)
    return out


def wire(array):
    return sha256(array.tobytes()).hexdigest()


def near(a,b,tolerance=2.e-11):
    x=np.asarray(a,float)
    y=np.asarray(b,float)
    require(x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all(),
            'incompatible numeric fields')
    error=float(np.max(np.abs(x-y)))
    require(error<tolerance,'numeric discrepancy')
    return error


def serialized(z,y,priors,F):
    # A second evaluation solely to reproduce posterior and risk hashes.
    # Match the public arithmetic order (including exp/log in the head).
    u,v=HEADS.T
    positives=z.sum(0)
    hit=np.array(y)@z
    neg=sum(y)-hit[:,None]
    pos=positives[:,None]
    state=prior(priors['late'])[:,None]*u**neg*(1-u)**(len(y)-pos-neg)*v**hit[:,None]
    state*=(1-v)**(pos-hit[:,None])
    states={'pooled':state/state.sum()}
    live=[]
    probabilities=[HEADS.T[row.astype(int)] for row in z]
    for key in SUBJECT:
        base=prior(priors[key])
        w=np.repeat((base/18)[:,None],18,axis=1)
        for p,b in zip(probabilities,y):
            if key=='late':live.append(wire(w))
            w=w*(p if b else 1-p)
            w/=w.sum()
        states[key]=w
    exponents=np.stack([len(y)-positives-sum(y)+hit,sum(y)-hit,positives-hit,hit],axis=1)
    likelihood=np.exp(exponents@np.log(np.array([1-u,u,1-v,v])))
    heads=(likelihood@HEADS)/likelihood.sum(1,keepdims=True)
    p,q=heads.T
    freq=F.mean(0)
    hashes={}
    for tag,state in states.items():
        a,b=(state@HEADS).T
        mean=a.sum()+F@(b-a)
        if tag=='pooled':
            r=np.square(p+F*(q-p)-mean[:,None]).mean(0)
        else:
            r=p*p-2*p*mean.mean()+mean@mean/len(F)+(q-p)*(
                (q+p)*freq-2*(mean@F)/len(F))
        hashes[tag]=(wire(state),wire(r))
    return hashes,live


def validate_forecasts(x,y,pred,hashes,forecast):
    require(len(forecast)==len(x)==len(y),'prefix length')
    max_error=0.
    for i,(v,commitment,check) in enumerate(zip(forecast,hashes,pred)):
        before={k:t for k,t in v.items() if k!='before'}
        require(v['before']==digest([x[:i+1],y[:i],before]),'pre-answer commitment')
        require(v['n']==i and v['state']==commitment and v['pair']==check[1],
                'pre-answer state')
        max_error=max(max_error,near(v['p'],check[0]))
    return max_error


@lru_cache(maxsize=2048)
def digital(raw,shift,masks,edit):
    """Check the full emitted instruction skeleton and its transition tables."""
    program=json.loads(raw)
    require(json.dumps(program,sort_keys=True,separators=(',',':'))==raw,'canonical graph')
    require(program['initial']==[1]*16 and program['out']==166,'D01 state')
    ops=program['nodes']
    require(len(ops)==167 and ops[0]==['input'] and ops[4:6]==[
        ['constant',1],['constant',0]],'D01 inputs')
    require(all(r[:2]==['gather',0] for r in ops[1:4]),'joint inputs')
    offsets,left,right=[a[2] for a in ops[1:4]]
    require((len(offsets),len(left),len(right))==(89,89,90),'token tables')
    for t in range(89):
        if t<8:
            i,b=divmod(t,2)
            if shift and b:i=ROUTE[i]
            j,k=i,b
        elif t<88:
            part,rem=divmod(t-8,16)
            i,j=divmod(rem,4)
            k=2+part
        else:
            i=j=0
            k=7
        if edit=='cut':j=i
        if edit=='sham':j=3-j
        require((offsets[t],left[t],right[t])==(4*k,i,j),'constraint address')
    require(right[-1]==0,'padding byte')
    # Local table columns correspond to 00, 01, 10, 11. The last row
    # accepts all assignments at the terminal marker.
    table=[1,1,0,0,0,0,1,1]+[m>>j&1 for m in masks for j in range(4)]+[1]*4
    prev=5
    for s in range(16):
        j=6+10*s
        pos=[s>>i&1 for i in range(4)]
        expected=[['read',s],['gather',2,[2*t for t in pos]],
                  ['gather',3,pos[::-1] if edit=='sham' else pos],
                  ['combine',j+1,j+2],['combine',1,j+3],['compare',j,4],
                  ['gather',j+4,table],['select',j+5,j+6,j],['write',s,j+7],
                  ['combine',prev,j]]
        require(ops[j:j+10]==expected,'assignment transition')
        prev=j+9
    require(ops[-1]==['gather',prev,[0]+[1]*16],'acceptance output')
    # Verify integer encodings as well as value equality.
    require(all(type(a)==int for a in program['initial']) and type(program['out'])==int,
            'D01 state type')
    require(all(all(type(v)==int for v in (a if type(a)==list else [a]))
                for op in ops for a in op[1:]),'D01 operands')
    require(len(ops)+sum(len(r[2]) for r in ops if r[0]=='gather')<=65536,'entry cap')
    return sha256(raw.encode()).hexdigest()


def eligibility(t):
    require(all(np.isfinite(t[k]) and t[k]>=0 for k in ('cpu','wall','kib')),'meter')
    return t['cpu']<=10 and t['kib']<=512*1024


def graph(item,winner,edit='intact',base=None):
    require(item['masks']==list(MASKS[winner]) and item['shift'] is (winner==WIDTH-1),
            'decision mapping')
    raw=item['raw']
    require(item['hash']==digital(raw,item['shift'],MASKS[winner],edit),'graph digest')
    require((item['cells'],item['nodes'],item['bytes'])==(16,167,len(raw.encode())),'VM cost')
    ok=eligibility(item['cost'])
    if base is not None:
        ok=ok and base['within'] and item['cost']['cpu']+base['cost']['cpu']<=10
        require(item['info']==dict(index=winner,base=base['hash']),'cut binding')
        require((edit=='intact')==(raw==base['raw']),'restoration')
    require(ok==item['within'],'eligibility')


def inspect(x,y,props,items,check,F,forecast):
    expected=decisions(x,y,props,F)
    hashes,states=serialized(matrix(x),y,props,F)
    live=items['live']
    numbers=0.
    winner=live['info']['index']
    for name in ARMS:
        item=items[name]
        v=item['info']
        for key,known in expected[name].items():
            if key in ('risk','masses','rank_masses','p_selected','winning_head','base'):
                numbers=max(numbers,near(v[key],known))
            else:
                require(v[key]==known,f'{name} {key}: {v[key]} vs {known}')
        rankname={'pooled':'pooled','untrained_ranking':'uniform'}.get(name,v['prior'])
        require((v['states'],v['risks'])==hashes[rankname],name+' state or loss bytes')
        if name=='live':
            numbers=max(numbers,validate_forecasts(x,y,forecast,states,v['forecasts']))
        else:require(v['forecasts']==[],'extra forecasts')
        graph(item,expected[name]['index'])
    for e in INTERVENTIONS:
        graph(items[e],winner,'intact' if e=='restore' else e,live)
    key=digest([x,y])
    require(all(v['prefix']==key for v in items.values()),'tape commitment')
    rec={k:v for k,v in live.items() if k not in ('cost','prefix','within')}
    require(check['digest']==digest(rec) and check['hash']==live['hash'],'live replay')
    eligibility(check['cost'])
    return numbers


def audit(root):
    integration=synthetic()
    F=matrix(integration).astype(float)
    practice=json.loads((root/'learning.json').read_bytes())
    require(len(practice)==8,'training roster')
    release=[]
    details={}
    overall=Counter()
    deltas=Counter()
    maximum=0.
    for buyer in BUYERS:
        def records(tag):
            path=root/f'{tag}-{buyer}.json.gz'
            release.append((path.name,sha256(path.read_bytes()).hexdigest()))
            rows=json.loads(gzip.decompress(path.read_bytes()))
            order=list(product(range(340200,340208),LAWS))
            require([(a['g'],a['k']) for a in rows]==order,'roster')
            return rows
        totals=Counter()
        for tag in ('learned','identity'):
            setup=json.loads((root/f'{tag}-{buyer}-setup.json').read_bytes())
            require(len(setup)>0,'setup')
            for log in setup:
                expected=dict(structures=WIDTH,groups=list(map(list,CLASSES)),ends=ENDS[:-1].tolist(),
                     integration=len(F),digest=digest(integration),
                     proposals=digest([[j==WIDTH-1,list(m)] for j,m in enumerate(MASKS)]),
                     setup_bytes=WIDTH*(89*2+(len(F)+1)*8))
                require(log['detail']==expected,'integration setup')
                eligibility(log['cost'])
                totals['setups']+=1
        rows=zip(records('tapes'),records('learned'),records('identity'),strict=True)
        profile={n:dict(comparisons=Counter(),controls=Counter(),membership=Counter()) for n in (16,32)}
        for evidence,candidate,replay in rows:
            h=evidence['g']-340200
            episode=practice[h]
            require(episode['h']==h and list(map(list,CLASSES))==episode['groups'],'practice pair')
            props=episode['priors']
            data=evidence['data']
            x,y=data['x'],data['y']
            require(len(x)==len(y)==32 and x[:2]==[[],[0,1]] and
                    all(type(v)==int and v in (0,1) for v in y),'tape format')
            for w in x:check_word(w)
            require(evidence['sha']==candidate['sha']==replay['sha']==digest([x,y]),'evidence lock')
            require(replay['practice']==candidate['practice']==digest(episode),'practice lock')
            arms=candidate['arms']
            require(set(arms)==set(ARMS+INTERVENTIONS),'methods')
            early,late=[arms['live'][key]['info']['forecasts'] for key in ('16','32')]
            require(early==late[:16],'causal prefix')
            forecast=prequential(x,y,props['late'])
            totals['unique_steps']+=len(x)
            for n in (16,32):
                items={arm:obj[str(n)] for arm,obj in arms.items()}
                try:
                    number=inspect(x[:n],y[:n],props,items,replay['checks'][str(n)],F,forecast[:n])
                except Exception as e:
                    raise ValueError((buyer,evidence['g'],evidence['k'],n)) from e
                maximum=max(maximum,number)
                totals['decisions']+=len(ARMS)
                totals['graphs']+=len(items)
                totals['checks']+=1
                totals['forecasts']+=n
                totals['overages']+=sum(not r['within'] for r in items.values())
                key=evidence['k']
                if key in ('Mesh','Stop'):
                    stats=profile[n]
                    best=items['live']['info']
                    live_id=best['index']
                    stats['controls']['return_'+str(key)]+=int(live_id>=BASE)
                    for arm in ARMS[1:]:
                        other=items[arm]['info']
                        changed=other['index']!=live_id
                        stats['comparisons'][arm]+=int(changed)
                        stats['membership'][arm]+=int(other['membership']!=best['membership'])
                        deltas[f'{n}_{arm}']+=int(changed)
                    stats['controls']['retained_family_'+str(key)]+=int(
                        (4 if key=='Mesh' else 5) in best['pair'])
        details[buyer]=dict(records=totals,dynamic=profile)
        overall.update(totals)
    return dict(files=dict(release),models=WIDTH,observed=overall,max_difference=maximum,
                dynamic_changes=deltas,per_buyer=details)


if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
    print(json.dumps(audit(root),indent=2,allow_nan=False))
