"""Chosen-action replay for the multi-copy buyer, using only its paid records."""
from collections import Counter
from pathlib import Path
from copy import deepcopy
import json
import numpy as np
if __package__:
    from . import pool_audit as a
else:
    import pool_audit as a

check=a.check


def concrete(template,flags):
    result=[]
    for i,j,k in template:
        if j<0:
            result.append([i,-j-1])
        else:
            result.append([i,j,0 if k<0 else int(flags[k])])
    return result+[[0]]


def verify(forms):
    for (keep,clear,r,p,q),items in forms:
        for v in range(1<<r):
            w=concrete(items,[(v>>i)&1 for i in range(r)])
            flags=[op[2] for op in w if len(op)==3]
            successes=[a.single(k,w,iter(flags)) for k in range(4)]
            check(successes==[keep,clear,(p>>v)&1,(q>>v)&1],'physical signature')
    check(len(forms)==89,'catalog')


def offers(n,forms):
    rng=np.random.default_rng(5112133+n)
    sections=[]
    inputs=[]
    represented=[]
    for signature,template in forms:
        r=signature[2]
        count={0:1,1:(160 if any(signature[:2]) else 4096),2:192,3:96,4:128}[r]
        encoded=np.zeros((count,9),dtype='u4')
        encoded[:,:5]=signature
        if count==4096:
            encoded[:,5]=np.arange(4096)
        elif r:
            encoded[:,5:5+r]=rng.integers(1<<12,size=(count,r))
            if r>=2:
                encoded[:count//8,6]=encoded[:count//8,5]
                encoded[count//8:count//4,6]=4095-encoded[count//8:count//4,5]
        words=np.repeat(a.encode([concrete(template,[0]*r)]),count,axis=0)
        for h,(i,j,k) in enumerate(template):
            if j>=0 and k>=0:
                words[:,h,2]=encoded[:,5+k]
        sections.append(encoded)
        inputs.append(words)
        represented.extend([len(sections)-1]*count)
    menu=np.concatenate(sections)
    return menu,np.concatenate(inputs),np.array(represented),rng.bit_generator.state,a.digest(menu.tolist())


def merit(post,words,rng,worlds,examples):
    atoms=post.samples(worlds,rng)
    references=a.histories(int(rng.integers(1<<30)),examples)
    target=a.predictions(atoms,references)
    reply=a.predictions(atoms,words)
    clean=reply.mean(axis=1)
    # Integer joint counts with at most 2,048 summands, exactly representable.
    together=(reply.astype('f')@target.astype('f').T).astype(float)
    centered=together/worlds-clean[:,None]*target.mean(axis=1)
    yes=1/16+7/8*clean
    uncertainty=max(.02,float(target.var(axis=1).mean()))
    gain=(centered**2).mean(axis=1)*(.875**2)/(yes*(1-yes))
    def h(x):
        return -(x*np.log2(x)+(1-x)*np.log2(1-x))
    normalized=(h(yes)-h(1/16))/(1-h(1/16))
    return normalized*(1+3*gain/uncertainty),clean,gain


def work(size,n,lines):
    return dict(offers=size,draws=n,simulated=lines,utility_cells=size*n,
                covariance_words=size*(n//64)*lines,labels=n*lines)


def inspect(post,entry,bundle):
    q,words,idx,state,_=bundle
    rng=np.random.default_rng(0)
    rng.bit_generator.state=deepcopy(state)
    value,_,_=merit(post,words,rng,512,64)
    best=np.argsort(-value,kind='stable')[:128].tolist()
    for k in range(89):
        members=np.flatnonzero(idx==k)
        best.append(int(members[np.argmax(value[members])]))
    finals=sorted(set(best))
    score,prob,gain=merit(post,words[finals],rng,2048,192)
    winner=int(np.argmax(score))
    check(finals[winner]==entry['offer_index'],'chosen action')
    check(prob[winner]==entry['est_probability'] and abs(gain[winner]-entry['est_gain'])<1.e-12,'forecast')
    check(entry['work']==[work(len(q),512,64),work(len(finals),2048,192)],'offer charges')
    return len(finals)


def audit(folder):
    forms=json.loads((folder/'shapes.json').read_bytes())['forms']
    verify(forms)
    bank={n:offers(n,forms) for n in range(2,32)}
    counts=Counter()
    positions=[]
    for j,record in enumerate(a.read(folder,'tapes','pooled')):
        tape=record['data']
        post=a.Distribution()
        x,y=tape['x'],tape['y']
        for n,(entry,w,bit) in enumerate(zip(tape['events'],x,y,strict=True)):
            check(entry['prefix']==a.digest([x[:n],y[:n],w]),'chronology')
            if n>=2:
                q,words,idx,_,sha=bank[n]
                at=entry['offer_index']
                check(0<=at<len(q) and entry['menu']==sha and entry['form']==int(idx[at]),'menu order')
                check(entry['code']==q[at].tolist() and entry['charged_forms']==89,'catalog code')
                check(np.array_equal(a.encode([w])[0],words[at]),'offered word')
                check(entry['work']==[work(len(q),512,64),work(entry['work'][1]['offers'],2048,192)],'billing')
                counts['logged_offers']+=1
                counts['multi_copy']+=int(sum(len(op)==3 for op in w)>1)
                # The first five serialized tapes span the full legal mode set.
                # On the others check the decisions immediately before both deadlines.
                if j<5 or n in (15,31):
                    finalists=inspect(post,entry,bank[n])
                    counts.update(replayed=1,initial=len(q),focused=finalists)
                    counts['replayed_multi_copy']+=int(sum(len(op)==3 for op in w)>1)
                    positions.append((j,n,at))
            post.accept(w,bit)
            post.prepare()
            check(post.mass==entry['mode_mass'] and sum(post.mass)==entry['evidence'],'prefix law masses')
            counts['evidence']+=1
    return dict(counts=counts,selected=a.digest(positions))


if __name__=='__main__':
    print(json.dumps(audit(a.ROOT),sort_keys=True,separators=(',',':')))
