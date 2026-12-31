"""Recreate the eight-query recipient study without importing its production code."""
from collections import Counter
from functools import cache
from fractions import Fraction as Q
from itertools import combinations, product
from math import log, sqrt
from pathlib import Path
import gzip
import json
import numpy as np
from joints.review import setting as a, integer_read as vm, selection_check as s, joint_policy
from joints.review.setting import require, sha

ROOT=Path(s.__file__).resolve().parents[1]
GROUPS=range(341200,341208)
LAWS=a.LAWS
BUYERS=('guard','flat')
CODES=(0,1,3,5,6,7,15)
IDEAL={'Mesh':6,'Stop':7,None:None}
BLANK=[1/7]*7


def records(name,donor=False):
    blob=gzip.decompress((ROOT/(name+'.json.gz')).read_bytes())
    data=json.loads(blob)
    require(blob==a.canonical(data),'archive encoding')
    keys=list(product(a.GROUPS if donor else GROUPS,LAWS))
    require([(r['g'],r['k']) for r in data]==keys,'panel')
    return dict(zip(keys,data))


def world(g,k):
    new=a.site(g,k)
    old=a.site(g-1000,k)
    return a.Site(new.shift,new.masks,(old.false_alarm+2)%6,(old.miss+2)%6,1-old.reverse)


def guard(y):
    # All 2^8 paths can be evaluated by declaring a notional fifth vote
    # even on the branches where the final query investigates a slot.
    require(len(y)==8 and all(type(t) is int and t in (0,1) for t in y),'8 replies')
    parity=[[0,2,9+16*j] for j in range(5)]
    split=[0,2,5,9,10]
    x=list(a.START)
    if y[0]==y[1]:
        return x+parity+[split],None
    x.append([])
    if y[0]!=y[2]:
        return x+parity,None
    experiment=[0,5,9,17]
    agreeing=y[3:7].count(y[0])
    last=[parity[0],experiment,parity[0],experiment,split][agreeing]
    positive=y[3:].count(y[0])
    return x+4*[experiment]+[last],('Stop' if positive>=4 else 'Mesh' if positive<=1 else None)


def exact_calls(site):
    # Integrate all possible adaptive eight-bit transcripts using integers.
    mass=Counter()
    for y in product((0,1),repeat=8):
        x,decision=guard(y)
        n=1
        for p,v in zip(site.prices(x),y):
            n*=p if v else 20-p
        mass[decision]+=n
    require(sum(mass.values())==20**8,'branch probabilities')
    return {k:Q(n,20**8) for k,n in mass.items()}


@cache
def menu():
    tests=[[3,4]]+[[i,2+j,9+16*m] for m,i,j in product(range(5),range(2),range(2))]
    words=joint_policy.menu()
    for i,j,r in product(range(2),range(2),(2,3)):
        for C in combinations(range(5),r):
            for dirs in product((0,1),repeat=r):
                words.append([i,2+j]+[9+16*m+3*d for m,d in zip(C,dirs)])
    rows={}
    for word,f in zip(words,s.matrix(words)):
        rows.setdefault(f.tobytes(),word)
    selected=list(rows.values())
    A=s.matrix(selected).astype(float)
    B=s.matrix(tests).astype(float)
    require(len(np.unique(B.T,axis=0))==s.WIDTH,'separation')
    detail=dict(tested=len(words),proposals=len(rows),words=sha(selected),basis=tests,
                structures=s.WIDTH,bytes=89*s.WIDTH*2+A.nbytes+B.nbytes)
    return selected,A,B,detail


def prior(code):
    weights=[12 if c==code and c not in (0,15) else 1 for c in CODES]
    return [p/sum(weights) for p in weights]


def initial(p):
    return np.repeat((s.prior(p)/18)[:,None],18,axis=1)


def posterior_update(w,z,b):
    chance=s.HEADS.T[z.astype(int)]
    m=w*(chance if b else (1-chance))
    return m/m.sum()


@cache
def offer(words,labels):
    x=list(map(list,words))
    y=list(labels)
    n=len(y)
    options,A,B,_=menu()
    w=initial(BLANK)
    for r,b in zip(s.matrix(x),y):
        w=posterior_update(w,r,b)
    # Direct conditional variance after both possible replies. Use the
    # covariance formula separately for reproducing the committed bytes.
    if n:
        fresh=s.counts(s.matrix(x),y)*s.prior(BLANK)[:,None]
        s.near(w,fresh/fresh.sum())
    t=w@s.HEADS
    d=t[:,1]-t[:,0]
    p=t[:,0].sum()+A@d
    z=B@w.sum(1)
    both=A@(B*d).T+B@t[:,0]
    after=both/p[:,None]
    other=(z-both)/(1-p[:,None])
    reduction=np.mean(p[:,None]*(after-z)**2+(1-p[:,None])*(other-z)**2,axis=1)
    gain=((both-p[:,None]*z)**2).mean(1)/(p*(1-p))
    s.near(gain,reduction)
    j=n if n<2 else int(np.argmax(np.round(reduction,13)))
    require(n<2 or j==int(np.argmax(np.round(gain,13))),'gain tie')
    return options[j],dict(p=float(p[j]),gain=float(gain[j]),index=j,
        risk=float(np.mean(z*(1-z))),options=len(A),state=s.wire(w),
        proposals=sha(p.tobytes()+gain.tobytes()))


def acquire(b,key,row):
    data=row['data']
    x,y,events=(data[k] for k in ('x','y','events'))
    require(len(x)==len(y)==len(events)==8 and row['bill']==a.tariff(x),'purchase bill')
    require(row['sha']==sha([x,y]) and row['within'] and s.eligibility(row['cost']),'purchase lock')
    require(a.noisy(world(*key).prices(x),a.uniforms(key[0]))==y,'physical response')
    if b=='guard':
        require(guard(y)==(x,data['call']),'guard path')
    else:
        require(data['call'] is None,'cross-policy advice')
    w=initial(BLANK)
    for j,(q,t,z) in enumerate(zip(x,events,s.matrix(x))):
        if b=='guard':
            p=float((w*s.HEADS.T[z.astype(int)]).sum())
            s.near(t['p'],p)
            event=dict(state=s.wire(w),p=t['p'],options=1)
        else:
            command,event=offer(tuple(map(tuple,x[:j])),tuple(y[:j]))
            require(q==command,'flat purchase')
        require(t==dict(event,prefix=sha([x[:j],y[:j],q,event])),'forecast or commitment')
        w=posterior_update(w,z,y[j])


def recipient_panel():
    paid={b:records('recipient-'+b) for b in BUYERS}
    targets=records('goals-reuse')
    meters={b:Counter() for b in BUYERS}
    for g in GROUPS:
        joint=[paid[b][g,k] for b,k in product(BUYERS,LAWS)]
        banned={tuple(q) for row in joint for q in row['data']['x']}
        first,removed,final,_=a.goals(g,banned)
        for k in LAWS:
            for b in BUYERS:
                row=paid[b][g,k]
                acquire(b,(g,k),row)
                meters[b].update(row['bill'])
            require(targets[g,k]==dict(g=g,k=k,initial=first,x=final,excluded=removed,
                truth=world(g,k).prices(final),digest=sha(final),purchases=[t['sha'] for t in joint]),
                'fresh designs or targets')
    return paid,targets,meters


def orientation(m):
    require(type(m) is int and 0<=m<16,'predicate')
    return min(sum(((m>>(j^flip))&1)<<j for j in range(4)) for flip in range(4))


def extract(raw):
    rows=json.loads(raw)['nodes']
    catalog=[rows[12+10*i][2] for i in range(16)]
    require(all(row==catalog[0] and len(row)==32 for row in catalog),'shared predicate table')
    table=catalog[0]
    codes=[orientation(sum(table[8+4*i+j]<<j for j in range(4))) for i in range(5)]
    require(len(set(codes))==1,'shared shape')
    return codes[0]


@cache
def examples():
    return s.matrix(s.synthetic()).astype(float)


def decision(x,y,profile):
    z=s.matrix(x)
    F=examples()
    head,w,mu,risk=s.ranking(F,z,y,s.prior(profile)[:,None])
    masses=s.groups(w[:,0])
    pair=s.pair(masses)
    bank=s.members('live',pair)
    j=int(bank[np.argmin(np.round(risk[bank,0],12))])
    loss=float(np.mean((mu[:,0]-head[j,F[:,j].astype(int)])**2))
    s.near(loss,risk[j,0])
    # This separate pass follows the issued serialization arithmetic exactly.
    state=initial(profile)
    for q,b in zip(z,y):
        state=posterior_update(state,q,b)
    s.near(state.sum(1),w[:,0])
    hits=np.asarray(y)@z
    pos=z.sum(0)
    u,v=s.HEADS.T
    coeffs=np.stack([len(y)-pos-sum(y)+hits,sum(y)-hits,pos-hits,hits],1)
    L=np.exp(coeffs@np.log(np.array([1-u,u,1-v,v])))
    h=(L@s.HEADS)/L.sum(axis=1,keepdims=True)
    s.near(h,head)
    left,right=(state@s.HEADS).T
    M=left.sum()+F@(right-left)
    lo,hi=h.T
    R=lo*lo-2*lo*M.mean()+M@M/len(F)+(hi-lo)*((hi+lo)*F.mean(0)-2*(M@F)/len(F))
    s.near(R,risk[:,0])
    require(j==int(bank[np.argmin(np.round(R[bank],12))]),
            "serialized ranking boundary")
    return dict(index=j,pair=pair,count=len(bank),membership=s.wire(bank),masses=masses,
        rank_masses=masses,risk=loss,winning_head=head[j],p_selected=w[j,0],prior='late',
        goals=len(F),bank=s.WIDTH,base=s.prior(profile)[-2:],states=s.wire(state),risks=s.wire(R))


def verify_fit(item,expected):
    info=item['info']
    require(set(info)==set(expected)|{'forecasts'},'fit fields')
    for key,v in expected.items():
        if key in ('risk','winning_head','p_selected','base','masses','rank_masses'):
            s.near(info[key],v)
        else:
            require(info[key]==v,'fit '+key)
    s.graph(item,expected['index'])


def sources():
    log=json.loads((ROOT/'learning.json').read_bytes())
    tapes=records('tapes-info',True)
    donors=records('learned-info',True)
    packets={}
    bills={'16':Counter(),'32':Counter()}
    for (g,k),row in donors.items():
        t=tapes[g,k]
        x,y=t['data']['x'],t['data']['y']
        record=log[g-340200]
        require(sha([x,y])==t['sha']==row['sha'] and sha(record)==row['practice'],'donor lineage')
        require(a.replies(g,k,x)==y and len(x)==32 and a.tariff(x)==t['bill']['32'],'donor data')
        require(t['within'] and s.eligibility(t['cost']),'donor purchase eligibility')
        for n in (16,32):
            require(t['bill'][str(n)]==a.tariff(x[:n]),'prefix charges')
            bills[str(n)].update(t['bill'][str(n)])
            m=row['arms']['live'][str(n)]
            require(m['prefix']==sha([x[:n],y[:n]]) and m['within'],'donor freeze')
            verify_fit(m,decision(x[:n],y[:n],record['priors']['late']))
            packets[g+1000,k,n]=extract(m['raw']),m['hash']
    return packets,bills


def packets_for(b,g,k,call,packets):
    # A relation key and sender commitment are kept separate. Only the
    # relation changes the recipient's prior.
    offers={'none':(None,None),'mesh':(6,None),'stop':(7,None)}
    for n in (16,32):
        p,source=packets[g,k,n]
        q=CODES[(CODES.index(p)+1)%len(CODES)]
        offers['opposite_'+str(n)]=packets[g,'Stop' if k=='Mesh' else 'Mesh',n]
        for label,value in (('intact',p),('restore',p),('deleted',None),('wrong',q)):
            offers[label+'_'+str(n)]=(value,source)
    out={name:(value,src,value) for name,(value,src) in offers.items()}
    if b=='guard':
        out['guard_only']=(None,None,IDEAL[call])
        for name,(v,src) in offers.items():
            if name!='none':
                out['gate_'+name]=(v,src,v if v==IDEAL[call] else None)
    return out


def check_program(item,expected,tape,source,packet,used):
    require((item['source'],item['packet'],item['used'])==(source,packet,used),'message')
    require(item['length']==int(packet is not None) and item['prefix']==tape['sha'],'wire')
    require(s.eligibility(item['wire']) and item['wire']['cpu']+item['cost']['cpu']<=10
            and item['within'],'receiver eligibility')
    require(item['info']['forecasts']==[],'recipient trace')
    verify_fit(item,expected)


def check_grade(tape,goal,item,score):
    require(score['prefix']==tape['sha'] and score['hash']==item['hash'],'grade origin')
    x=tape['data']['x']
    y=tape['data']['y']
    words=x+goal['x']
    z,cost=vm.evaluate(item['raw'],tuple(map(tuple,words)))
    require(z==a.feasible(words,item['shift'],item['masks']),'D01 vs set intersection')
    require(z[:8]==score['fit_z'] and z[8:]==score['z'],'score bit vectors')
    require(all(item[k]==cost[k] for k in ('nodes','bytes','cells')),'machine cost')
    require(s.eligibility(score['cost']) and score['within'],'score eligibility')
    h=a.head(z[:8],y)
    q,long,_=a.quality(h,z[8:],goal['truth'])
    s.near(h,score['head'])
    s.near(h,item['info']['winning_head'])
    s.near([q,long],[score['q'],score['long']])
    return (q,long)


def setups():
    n=s.WIDTH
    d=dict(structures=n,groups=list(map(list,s.CLASSES)),ends=s.ENDS[:-1].tolist(),
           integration=len(examples()),digest=sha(s.synthetic()),
           setup_bytes=89*2*n+examples().nbytes+8*n,
           proposals=sha([(j==n-1,m) for j,m in enumerate(s.MASKS)]))
    counts={}
    for tag,b in product(('transfer','recipient'),BUYERS):
        name=tag+'-'+b
        rows=json.loads((ROOT/(name+'-setup.json')).read_bytes())
        require(rows and all(e['detail']==(d if tag=='transfer' else menu()[3])
                             and s.eligibility(e['cost']) for e in rows),'workspace accounting')
        counts[name]=len(rows)
    return counts


def evaluate(b,tapes,targets,packets):
    fits=records('transfer-'+b)
    grades=records('grade-transfer-'+b)
    counts=Counter()
    out={}
    for (g,k),t in tapes.items():
        row=fits[g,k]
        gr=grades[g,k]
        target=targets[g,k]
        require(t['sha']==row['sha']==gr['sha'] and gr['goals']==target['digest'],'lineage')
        s.near(gr['sentinel'],1-sum((10-p)**2 for p in target['truth'])/25600)
        x,y,call=(t['data'][j] for j in ('x','y','call'))
        offers=packets_for(b,g,k,call,packets)
        require(offers.keys()==row['arms'].keys()==gr['arms'].keys(),'arm set')
        options={}
        by_profile={}
        for name,(packet,src,used) in offers.items():
            candidate=row['arms'][name]
            grade=gr['arms'][name]
            require(candidate.keys()==grade.keys()=={'8'},'deadline')
            item=candidate['8']
            profile=tuple(prior(used))
            if profile not in options:
                options[profile]=decision(x,y,profile)
                counts['profiles']+=1
            check_program(item,options[profile],t,src,packet,used)
            q,long=check_grade(t,target,item,grade['8'])
            fingerprint=(item['raw'],q,long)
            require(by_profile.setdefault(profile,fingerprint)==fingerprint,'prior alias')
            out[g,k,name]=dict(q=q,long=long,hash=item['hash'],packet=packet,
                               used=used,shape=extract(item['raw']))
            counts.update(fits=1,VM_replies=264,wire_bytes=item['length'])
            if name.startswith('gate_'):
                alias='none' if used is None else 'guard_only'
                ref=out[g,k,alias]
                require((ref['hash'],ref['q'],ref['long'])==(item['hash'],q,long),'gate fallback')
                counts['gate_rejected' if used is None else 'gate_accepted']+=1
        counts['distinct_local_programs']+=len({z[0] for z in by_profile.values()})
    return out,counts


def summarize(paths,keys,name,base='none'):
    series=[paths[g,k,name] for g,k in keys]
    ref=[paths[g,k,base] for g,k in keys]
    change=[v['q']-r['q'] for v,r in zip(series,ref)]
    return dict(Q=float(sum(v['q'] for v in series)/len(series)),
                long=float(sum(v['long'] for v in series)/len(series)),
                delta=float(sum(change)/len(series)),
                harm_over_2=sum(t < -Q(1,50) for t in change),minimum=float(min(change)),
                changed=sum(v['hash']!=r['hash'] for v,r in zip(series,ref)),
                active=sum(v['used'] not in (None,0,15) for v in series),
                emitted=sum(v['shape']==v['used'] and v['used'] not in (None,0,15) for v in series))


def main():
    packets,bill=sources()
    paid,targets,meters=recipient_panel()
    report=dict(donor_prefix_bill=bill,recipient_bill=meters,setups=setups(),
                exclusions=sum(len(targets[g,LAWS[0]]['excluded']) for g in GROUPS))
    report['calls']={k:[paid['guard'][g,k]['data']['call'] for g in GROUPS] for k in LAWS}
    report['issued']={k:{str(n):[packets[g,k,n][0] for g in GROUPS] for n in (16,32)} for k in LAWS}
    report['p_wrong_call']={k:[float(exact_calls(world(g,k))['Stop' if k=='Mesh' else 'Mesh'])
                                 for g in GROUPS] for k in LAWS[-2:]}
    reports={}
    for b in BUYERS:
        paths,counts=evaluate(b,paid[b],targets,packets)
        names=sorted({name for _,_,name in paths})
        report[b]=dict(checks=counts,by_law={})
        reports[b]=paths
        for k in LAWS:
            keys=[(g,k) for g in GROUPS]
            report[b]['by_law'][k]={name:summarize(paths,keys,name) for name in names
                if name.split('_')[0] not in ('deleted','restore') and '_deleted_' not in name
                and '_restore_' not in name}
    diffs={}
    for k in LAWS:
        diffs[k]={}
        for name in ('none','guard_only','gate_intact_16','gate_intact_32'):
            d=[reports['guard'][g,k,name]['q']-reports['flat'][g,k,'none']['q'] for g in GROUPS]
            diffs[k][name]=dict(mean=float(sum(d)/8),losses_over_2=sum(v < -Q(1,50) for v in d))
    report['against_flat_none']=diffs
    methods=[(b,m) for b in BUYERS for m in sorted({t[-1] for t in reports[b]})]
    # One family over ordered pairs, all five laws and Q plus long Q.
    multiplicity=2*len(LAWS)*len(methods)*(len(methods)-1)
    radius=sqrt(2*log(2*multiplicity/.05)/len(GROUPS))
    widest=0
    for k,score in product(LAWS,('q','long')):
        means=[sum(reports[b][g,k,m][score] for g in GROUPS)/len(GROUPS) for b,m in methods]
        widest=max(widest,float(max(means)-min(means)))
    require(radius>=1+widest,'nonvacuous interval')
    report['family']=dict(ordered=multiplicity,methods=len(methods),radius=radius,
                          max_abs_difference=widest,all_intervals=[-1,1])
    print(json.dumps(report,sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
