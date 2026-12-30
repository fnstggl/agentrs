"""Reconstruct eight-row recipient experiments from three archives, without learner imports."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
from math import log, sqrt
from pathlib import Path
from random import Random
import base64
import json
import lzma
import numpy as np

if __package__:
    from . import deployed as d
else:
    from rheology.review import deployed as d

r,f,check=d.r,d.f,d.check
VERSIONS=('live','conditional')
CONDITIONS=('intact','delete','wrong','restore','guard','guard_wrong')
CONVENTIONAL=('none','integer','binary','nnls','separate')
ARMS=tuple(f'{v}_{c}' for v,c in product(VERSIONS,CONDITIONS))+CONVENTIONAL+('reference',)
KINDS=('snap','slide')
INDEX=list(product(d.GROUPS,KINDS,(0,1)))


def canonical(packet):
    return json.dumps(packet,sort_keys=True,separators=(',',':'),allow_nan=False)


def archive(file):
    path=Path('rheology',file+'.xz.b64')
    if file=='transport' and not path.exists():
        content=b''.join(Path(f'rheology/.cache/transport-{h}-{kind}-{flag}.json').read_bytes()+b'\n'
                         for h,kind,flag in INDEX)
    else:
        content=lzma.decompress(base64.b64decode(path.read_bytes().strip(),validate=True))
    return list(map(json.loads,content.splitlines())),sha256(content).hexdigest()


def packets(a,b):
    check(b['paid']==r.sha(a['paid']),'donor provenance')
    check(a['bill']['live']['posterior']==b['costs']['conditional']['posterior'],'donor weights')
    out={}
    for ver,donor in zip(VERSIONS,(a,b)):
        members=r.coefficients(donor['specs'][ver])
        frozen=r.assembly(members)[0]
        check(all(donor['caps'][n]['outputs'][ver][0]==frozen for n in ('16','32')),'donor freeze')
        ids=[j for j,v in members if j<568]
        check(len(ids)<=16 and sorted(set(ids))==ids,'donor support')
        shifted=sorted((j+197)%468 if j<468 else 468+(j-468+43)%100 for j in ids)
        check(len(set(shifted))==len(ids) and sum(j<468 for j in ids)==sum(j<468 for j in shifted),
              'wrong packet family or size')
        out[ver]=ids,shifted
    return out


def regenerate(h,kind,flag):
    rng=Random(647529+h+100*flag)
    codes=rng.sample(range(75),75)
    # The industrial unit and the donor share identifiers in physical coordinates
    # only on the related arm. The observed channel has a fresh calibration.
    before=r.device(h+5400*flag,kind)[0]
    law=([(j,rng.randrange(1,9)) for j,_ in before],1)
    rows=[]
    trace=[]
    channel=[]
    def observe(word):
        packet=[codes[x+25*(p-1)] for x,p in word]
        decoded=[list(divmod(codes.index(a),25)) for a in packet]
        check([[x,p+1] for p,x in decoded]==word,'adapter')
        out=int(r.readings(law,f.values([word]))[0])
        rows.append([word,out])
        channel.append([packet,out])
    observe(r.ZERO)
    observe(r.FULL)
    for menu in r.menu(631000+h)[:6]:
        x=f.design([w for w,_ in rows])
        # Preserve exact arithmetic of calibration. The two forms can round differently.
        y=np.array([(1000-v)/1000 for w,v in rows])
        score,votes,guess=r.select(x,y,f.design(menu),None)
        j=int(score.argmax())
        trace.append(dict(i=j,pred=votes[:,j].tolist(),candidate=guess,value=float(score[j])))
        observe(menu[j])
    return law,codes,rows,channel,trace


def solve(x,y,available):
    # Membership affects the greedy entry criterion. The selected face uses
    # no donor gains and always uses the original unweighted design.
    prior=np.ones(568)
    prior[available]=3
    X=np.asfortranarray(x[:,:568])
    length=np.linalg.norm(X,axis=0)
    face=[]
    weight=np.empty(0)
    partial=y
    for _ in range(48):
        if len(face)==16:
            break
        scores=((X.T@partial)*prior)/length
        scores[face]=-np.inf
        chosen=int(scores.argmax())
        if scores[chosen]<1.e-9:
            break
        face.append(chosen)
        weight=np.r_[weight,0.]
        while face:
            B=X[:,face]
            z=np.linalg.solve(B.T@B+1.e-5*np.eye(len(face)),B.T@y)
            bad=z<=0
            if not bad.any():
                weight=z
                break
            frac=np.min(weight[bad]/np.maximum(1.e-16,weight[bad]-z[bad]))
            weight+=frac*(z-weight)
            face=[k for k,m in zip(face,weight) if m>1.e-10]
            weight=weight[weight>1.e-10]
        partial=y-X[:,face]@weight
    return [[int(j),float(m)] for j,m in zip(face,weight) if m>1.e-9] or [[568,1.]]


def binding(x,y,ids,guard):
    errors=[]
    use=True
    if guard:
        for j in range(2,8):
            keep=np.arange(8)!=j
            errors.append([abs(float(x[j]@r.vector(solve(x[keep],y[keep],active)))-y[j])
                           for active in ([],ids)])
        losses=np.array(errors).sum(0)
        use=bool(losses[0]>losses[1])
    return solve(x,y,ids if use else []),use,errors


def check_entry(record,expected,ids,guard,solution):
    spec,use,errors=solution
    wire=canonical(ids)
    check(record.get('wire','[]')==wire and record['bytes']==len(wire.encode()),'packet encoding')
    check(record['choose'] is use and np.allclose(record['errors'],errors,rtol=0,atol=1.e-12),'guard')
    check(record['words']==8*569+8*48*(13 if guard else 1),'binding work')
    check(expected==spec,'recipient fit')
    return spec


def verify_case(row,a,b):
    h,k,flag=row['group'],row['kind'],row['adverse']
    check((h,k)==(a['group'],a['kind'])==(b['group'],b['kind']),'donor membership')
    exported=packets(a,b)
    law,codes,rows,stream,trace=regenerate(h,k,flag)
    check(row['labels']==codes and row['channel']==stream,'renamed sensor')
    check(row['trace']==trace and row['paid']==rows,'recipient acquisition')
    check(row['charge']==112,'measurements')
    work=sum(569*(48+n)+144*(n+1) for n in range(2,8))
    check(row['acquisition']==work,'acquisition work')
    billing=row['bill']
    check(set(billing)==set(ARMS)-{'reference'} and set(row['specs'])==set(ARMS),'arms')
    for event in billing.values():
        check(work+event['words']<=10_000_000 and event['cpu']>=0,'budget')
    words,labels=zip(*rows)
    raw=f.values(words)
    x,y=raw/f.SCALE,(1000-np.array(labels))/1000
    specs={}
    for version in VERSIONS:
        normal,scrambled=exported[version]
        for treatment in CONDITIONS:
            tag=f'{version}_{treatment}'
            guard=treatment.startswith('guard')
            incoming=[] if treatment=='delete' else scrambled if 'wrong' in treatment else normal
            check('wire' in billing[tag],'packet present')
            specs[tag]=check_entry(billing[tag],row['specs'][tag],incoming,guard,
                                   binding(x,y,incoming,guard))
    specs['none']=check_entry(billing['none'],row['specs']['none'],[],False,binding(x,y,[],False))
    for key in ('nnls','separate'):
        specs[key]=r.fit(x,y,None,key)
        check(billing[key]['words']==8*(569+4*48),'conventional work')
    for key in ('integer','binary'):
        info=billing[key]
        check(info['words']==d.meter(info,raw,1000-np.array(labels)),'integer work')
        specs[key]=row['specs'][key]
    specs['reference']=[[j,float(f.SCALE[j]*m)] for j,m in law[0]]
    check(specs==row['specs'],'complete assignments')
    # Deliberately evaluate even outputs recorded as aliases.
    held=r.goals(881200+h+100*flag)
    check(not {r.sha(q) for q in held}&{r.sha(q) for q in r.goals(h)},'donor goal overlap')
    future=d.both(held)
    truth=r.readings(law,future).tolist()
    result=row['results']
    r.compare(result,specs,raw,future,labels,truth)
    first={}
    aliases={}
    steps=0
    for key in ARMS:
        code,_,_,_,charge=result['outputs'][key]
        if code in first:
            aliases[key]=first[code]
        else:
            first[code]=key
            steps+=charge
    check(aliases==result['aliases'],'aliases')
    details=Counter(vm=steps,nominal=sum(q[4] for q in result['outputs'].values()),aliases=len(aliases),
                    max_arm=work+max(q['words'] for q in billing.values()))
    truth={j for j,v in law[0]}
    donor_truth={j for j,v in r.device(h,k)[0]}
    details['related_true_ids']=len(donor_truth&truth)
    for name,(normal,scrambled) in exported.items():
        key=lambda s:name+'_'+s
        outputs=result['outputs']
        check(outputs[key('intact')]==outputs[key('restore')] and
              outputs[key('delete')]==outputs['none'],'restoration')
        details[key('packet_size')]=len(normal)
        details[key('truth_hits')]=len(truth&set(normal))
        details[key('wrong_hits')]=len(truth&set(scrambled))
        details[key('shift_overlap')]=len(set(normal)&set(scrambled))
        details[key('different_bytes')]=int(len(canonical(normal))!=len(canonical(scrambled)))
        details[key('wire_bytes')]=len(canonical(normal))
        details[key('restore_alias')]=int(key('restore') in aliases)
        details[key('guard_accept')]=int(billing[key('guard')]['choose'])
        details[key('wrong_accept')]=int(billing[key('guard_wrong')]['choose'])
        details[key('donor_count')]=len(set(normal)&{j for j,_ in specs[key('intact')]})
        details[key('sender_words')]=a['trace'][13]['cost']+(
                a['bill']['live']['words'] if name=='live' else b['costs']['conditional']['words'])
    return details,result['score']


def interval(raw):
    # 24 paired exploratory contrasts. Use the conservative simultaneous
    # bounded-data width for eight independent groups, not 1,024 goals.
    alpha=.05/(4*24)
    width=sqrt(2*log(1/alpha)/len(raw))
    if not any(raw):
        width=min(width,1-alpha**(1/len(raw)))
    mean=sum(raw)/(128*len(raw))
    return dict(deltas=raw,mean=mean,low=max(-1.,mean-width),high=min(1.,mean+width))


def sources():
    result={}
    checksums={}
    for key in ('study-live','compress'):
        rows,checksums[key]=archive(key)
        check([(q['group'],q['kind']) for q in rows]==list(product(d.GROUPS,r.KINDS)),'donor order')
        result[key]={(q['group'],q['kind']):q for q in rows}
    rows,checksums['transport']=archive('transport')
    check([(q['group'],q['kind'],q['adverse']) for q in rows]==INDEX,'recipient order')
    return rows,result,checksums


def run():
    rows,donors,checksums=sources()
    counts={}
    total={}
    by={}
    high=0
    for row,(h,k,a) in zip(rows,INDEX,strict=True):
        metrics,scores=verify_case(row,donors['study-live'][h,k],donors['compress'][h,k])
        high=max(high,metrics.pop('max_arm'))
        date=k+('_adverse' if a else '_related')
        counts.setdefault(date,Counter()).update(metrics)
        total.setdefault(date,Counter()).update(scores)
        by[h,k,a]=scores
    contrasts={}
    for kind,version,guard in product(KINDS,VERSIONS,(False,True)):
        v=version+('_guard' if guard else '_intact')
        wrong=version+('_guard_wrong' if guard else '_wrong')
        for label,a,x,y in (('gain',0,v,'none'),('specific',0,v,wrong),('harm',1,'none',v)):
            diffs=[by[h,kind,a][x]-by[h,kind,a][y] for h in d.GROUPS]
            contrasts[f'{kind}_{v}_{label}']=interval(diffs)
    check(len(contrasts)==24,'contrast family')
    return dict(source=checksums,meters=counts,max_arm=high,scores=total,contrasts=contrasts)


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True))
