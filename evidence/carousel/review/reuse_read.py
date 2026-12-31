"""Reconstruct the registered short recipient experiment from its public receipts."""
from collections import Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import json
import numpy as np
from carousel.review import read_motion as physical
from carousel.review import read_factor, read_picker, sequence_read
from carousel.review.read_contact import sessions

check=physical.require
digest=physical.sha
START=tuple(range(0,12,2))
PAIRS=list(combinations(START,2))
LABELS=('intact','wrong','misleading','absent','deleted','restore')


def relations(code):
    """Decode to equality tests on two start sites, with a delay flag."""
    check(type(code) is list and len(code)<=15 and code==sorted(code),'contact order')
    check(all(type(v) is int and 1<=v<=30 for v in code),'edge type')
    fields=[(*PAIRS[(v-1)//2],v%2==0) for v in code]
    check(len(set(p[:2] for p in fields))==len(fields),'repeated site pair')
    return fields


def message(spec):
    ids=spec[0]
    relations(ids)
    return bytes([len(ids)]+ids)


def unpack(blob):
    check(type(blob) is bytes and len(blob)>0 and blob[0]+1==len(blob),'wire length')
    value=list(blob[1:])
    relations(value)
    return value


def cyclic(blob):
    following=dict(zip(START,START[1:]+START[:1]))
    shifted=[]
    for a,b,hold in relations(unpack(blob)):
        slot=tuple(sorted((following[a],following[b])))
        shifted.append(2*PAIRS.index(slot)+1+int(hold))
    return bytes([len(shifted)]+sorted(shifted))


def overhead(*charges):
    physical.eligible(*charges)
    return dict(cpu=sum(v['cpu'] for v in charges),wall=sum(v['wall'] for v in charges),
                kib=max(v['kib'] for v in charges))


def simulate(ids,rows,words):
    """Independent semantics in start-site coordinates. No stored donor table."""
    length=len(words)
    jump=np.column_stack((np.zeros(6,int),rows))
    loc=np.tile(START,(length,1))
    hold=np.zeros_like(loc,bool)
    links=[(START.index(a),START.index(b),wait) for a,b,wait in relations(ids)]
    for tick in words[:,:-1].T:
        proposal=(loc+np.where(hold,0,jump[:,tick].T))%13
        cancel=np.zeros_like(hold)
        delay=np.zeros_like(hold)
        for i,j,wait in links:
            hit=proposal[:,i]==proposal[:,j]
            active=delay if wait else cancel
            active[:,i]|=hit
            active[:,j]|=hit
        loc=np.where(cancel,loc,proposal)
        hold=delay&~hold
    return np.count_nonzero((loc-words[:, -1,None])%13<4,axis=1)


def grade(t,artifact,record,g):
    """Every endpoint is a new binding and refit at sixteen."""
    truth,shift=physical.device(g,t['k'])
    questions=physical.jobs(g)
    values=[np.asarray(t['x'][:16])]+questions
    observations=np.concatenate([simulate(*artifact['spec'],p) for p in values])
    machine=sessions(artifact['raw'],sum((v.tolist() for v in values),[]))
    check(np.array_equal(observations,machine),'joint semantics vs bytes')
    truth_data=np.concatenate([physical.trajectory(truth,p)[0][:,-1] for p in questions])
    target=(truth_data+shift)%7
    x,y=t['x'][:16],t['y'][:16]
    tally=[int(np.sum((observations[:16]+d)%7==y)) for d in range(7)]
    h=tally.index(max(tally))
    test=observations[16:]
    predictions=((test+h)%7).astype('u1')
    achieved=(target==predictions).reshape(2,128).sum(1).tolist()
    ok=t['ok'] and physical.eligible(artifact['cost'],record['fee'])
    physical.eligible(record['execution'])
    expected=dict(head=h,hits=tally,artifact=digest(artifact['raw'].encode()),
                  fee=record['fee'],execution=record['execution'],prefix=digest([x,y]),
                  prediction=predictions.tobytes().hex(),feature=digest(test.astype('u1').tobytes()),
                  strata=achieved,ok=ok,q=sum(achieved)/256 if ok else 0.)
    check(physical.pack(expected)==physical.pack(record),'fresh decisions')
    return sum(achieved) if ok else 0


def donors(root):
    parents={}
    parts={}
    archives=[physical.archive(root,stage+'-rival') for stage in
              ('buy','challenge','revised','grade-revised')]
    for t,initial,selection,assessment in zip(*archives,strict=True):
        physical.verify(t,'rival')
        check(all(z['sha']==t['sha'] for z in (initial,selection,assessment)),'source tape')
        prefix=digest([t['x'][:16],t['y'][:16]])
        ancestor=initial['arms']['medoid']
        check(ancestor['spec']==ancestor['work']['medoid'] and ancestor['prefix']==prefix,'initial anchor')
        physical.machine(ancestor)
        chosen=selection['arms']['learned']
        path=selection['paths']['16']['learned']
        step=int(np.argmax(np.round(path['cumulative'],12)))
        check(step==path['best']==chosen['work']['index'],'donor stop')
        check(chosen['prefix']==prefix and chosen['upstream']==ancestor['sha'],'donor lineage')
        check(chosen['spec']==[path['programs'][step],ancestor['spec'][1]],'donor spec')
        graph=sequence_read.graph(*chosen['spec'])
        check(all(chosen[k]==v for k,v in graph.items()),'donor bytes')
        check(chosen['cost']==overhead(ancestor['cost'],path['cost'],chosen['emit']),'donor fit')
        decision=assessment['arms']['learned']['16']
        grade(t,chosen,decision,t['g'])
        key=(t['g'],t['k'])
        parents[key]=chosen
        parts[key]=dict(purchase=t['cost'],fit=chosen['cost'],calibration=decision['fee'])
    return parents,parts


@lru_cache(None)
def choice(encoded):
    x,y=json.loads(encoded)
    return read_factor.action(x,y)


def receiver(t,trial):
    g=t['g']+1000
    check(g==t['installation']==trial['installation'],'new installation')
    x,y=t['x'],t['y']
    code=(y[0]-2)%7
    check(len(x)==len(y)==len(t['seals'])==16 and x[:2]==physical.OPEN,'tape')
    check(all(type(w) is list and len(w)==6 and all(type(j) is int for j in w) for w in x)
          and all(type(q) is int and 0<=q<7 for q in y),'legal values')
    check(digest([x,y])==t['sha']==trial['sha'],'recipient pair')
    check([t[k] for k in ('moves','extra_moves','resets','broadcasts','sites','replies')]
          ==[128,0,16,80,16,16],'physical charges')
    check(t['ok']==physical.eligible(t['cost']),'meter')
    physical.eligible(t['replay'])
    actual,offset=physical.device(g,t['k'])
    check(((physical.trajectory(actual,x)[0][:,-1]+offset)%7).tolist()==y and code==offset,'recipient')
    work=Counter()
    for j,w in enumerate(x):
        check(t['seals'][j]==digest([x[:j],y[:j],w]),'pre-reply seal')
        if j>=2:
            guess,_,_,bill=choice(physical.pack([x[:j],[(q-code)%7 for q in y[:j]]]))
            check(guess==w,'short buyer')
            work.update(bill)
    estimate=trial['work']
    parent=estimate['medoid']
    base=[0,[physical.BASE]*6]
    check(estimate['orders']==16 and estimate['offset']==code,'calibration input')
    perfect=((physical.trajectory(base,x)[0][:,-1]+code)%7).tolist()==y
    if code in (0,1):
        check(estimate['literal_checks']==16,'literal bill')
    if code<=1 and perfect:
        check(estimate['literal'] and trial['project']==parent==base,'control')
    else:
        check(not estimate['literal'],'false control')
        read_picker.check(x,y,parent,trial['project'],estimate)
    check(((physical.trajectory(parent,x)[0][:,-1]+code)%7).tolist()==y,'support')
    return parent[1],work


def unit(t,trial,parents):
    rows,bill=receiver(t,trial)
    key=(t['g'],t['k'])
    alt=(t['g'],'Dwell' if t['k']=='Yield' else 'Yield')
    original,other=parents[key],parents[alt]
    check(original['sha']==trial['original'] and other['sha']==trial['other'],'source id')
    main,misleading=message(original['spec']),message(other['spec'])
    menu=dict(intact=main,restore=main,wrong=cyclic(main),misleading=misleading,
              absent=bytes([0]),deleted=bytes([0]))
    outcomes=trial['outcome']
    check(set(outcomes)==set(menu),'inventory')
    scores={}
    graphs={}
    displays={}
    ledger={k:trial[k] for k in ('strip','other_strip','rewire','fit')}
    for label,packet in menu.items():
        submitted=outcomes[label]
        check(submitted['wire']==packet.hex(),'packet content')
        bound=unpack(packet)
        check(submitted['spec']==[bound,rows],'recipient binding')
        graph=sequence_read.graph(bound,rows)
        check(graph['bytes']<=10**6,'binary size')
        graphs[label]=graph
        graph['cost']=overhead(trial['fit'],submitted['bind'])
        check(graph['cost']==submitted['cost'],'recipient fit bill')
        result=submitted['result']
        scores[label]=grade(t,graph,result,t['installation'])
        displays[label]=[result[k] for k in ('artifact','head','hits','prediction')]
        ledger[label+'_bind']=submitted['bind']
        ledger[label+'_refit']=result['fee']
        ledger[label+'_execution']=result['execution']
    check(displays['intact']==displays['restore'] and displays['deleted']==displays['absent'],
          'deletion and restoration')
    check(graphs['intact']['cells']==graphs['wrong']['cells'],'rotation preserves state size')
    check(Counter(v%2 for v in main[1:])==Counter(v%2 for v in menu['wrong'][1:]),'contact types')
    deltas={k:v-scores['absent'] for k,v in scores.items()}
    line=dict(g=t['g'],kind=t['k'],installation=t['installation'],hits=scores,
              eligibility={k:v['result']['ok'] for k,v in outcomes.items()},
              intact_bytes=len(main),other_bytes=len(misleading),wrong_identical=main==menu['wrong'],
              misleading_identical=main==misleading,empty=len(main)==1,
              matching_rows=rows==original['spec'][1],
              cancellations=sum(i%2 for i in main[1:]),
              hold_edges=sum(i%2==0 for i in main[1:]),
              alias_to_intact={k:displays[k][-1]==displays['intact'][-1] for k in LABELS},
              same_prediction={k:displays[k][-1]==displays['absent'][-1] for k in LABELS},
              predictions=digest(displays),deltas=deltas)
    ledger.update(buy=t['cost'],buyer_replay=t['replay'])
    return line,bill,ledger


def summary(cases):
    out={}
    for m in LABELS:
        delta=[c['deltas'][m] for c in cases]
        out[m]=dict(hits=sum(c['hits'][m] for c in cases),net=sum(delta),
             harm_02=sum(-d*50>256 for d in delta),worse=sum(d<0 for d in delta),
             better=sum(d>0 for d in delta),smallest=min(delta),largest=max(delta),
             eligible=sum(c['eligibility'][m] for c in cases),
             unchanged_predictions=sum(c['same_prediction'][m] for c in cases))
    return out


def totals(rows):
    return {k:overhead(*(q[k] for q in rows)) for k in rows[0]}


def run(root=Path('carousel')):
    given,charges=donors(root)
    tapes=physical.archive(root,'buy-reuse')
    tests=physical.archive(root,'reuse')
    logs=[]
    effort=Counter()
    parts=[]
    for t,trial in zip(tapes,tests,strict=True):
        row,usage,bills=unit(t,trial,given)
        logs.append(row)
        effort.update(usage)
        parts.append(bills)
    contrasts={}
    for m in ('wrong','misleading'):
        changed=[v for v in logs if not v['empty'] and not v[m+'_identical']]
        difference=[v['hits']['intact']-v['hits'][m] for v in changed]
        contrasts[m]=dict(nonempty_wire_changed=len(changed),
            prediction_changed=sum(not v['alias_to_intact'][m] for v in changed),
            intact_better=sum(g>0 for g in difference),intact_worse=sum(g<0 for g in difference),
            intact_minus_changed=sum(difference))
    return dict(cases=logs,all=summary(logs),nonempty_contrasts=contrasts,
                by_kind={k:summary([r for r in logs if r['kind']==k]) for k in physical.LAWS},
                recovered_sensor_work=dict(effort),recipients=totals(parts),donors=totals(list(charges.values())),
                source_orders_recorded=40*32,source_orders_used_for_fit=40*16,recipient_orders=40*16,
                source_moves_recorded=40*256,recipient_moves=40*128,
                recipient_grade_count=6*40,donor_grade_count=40)


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
