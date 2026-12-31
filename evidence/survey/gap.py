"""Separate a lack of local evidence from errors in reference choice and relational prediction."""
import numpy as np
from .records import read,require,measure,archive
from .grammar import operands
from .release import REFERENCE
from .grade import BUYERS


def patterns(a,b,r=3):
    # Every prediction of the circular three-step 3x3 convolution is a
    # function of a 7x7 window. Antisymmetry forces ties on a blank window.
    window=np.lib.stride_tricks.sliding_window_view(np.pad(a,((0,0),(r,r),(r,r)),mode='wrap'),
                                                   (2*r+1,2*r+1),axis=(1,2))
    x=window[b!=0].reshape(-1,(2*r+1)**2)
    t=b[b!=0]
    blank=~x.any(1)
    anchor=x[np.arange(len(x)),(x!=0).argmax(1)]
    view=x*anchor[:,None]
    _,ids=np.unique(view,axis=0,return_inverse=True)
    neg=np.bincount(ids,weights=(t*anchor==-1))
    pos=np.bincount(ids,weights=(t*anchor==1))
    return dict(radius=r,events=len(t),blank=int(blank.sum()),strict_upper=int(np.maximum(pos,neg).sum()),
                symmetric_conflicts=int(np.minimum(pos,neg).sum()))


def analyze(t,stage,goal,truth,grade):
    out={}
    if t['k'] not in ('Lag','Run'):
        return out
    target=np.abs(goal['y'])-1
    code=REFERENCE[truth['kind']]
    true=np.array(truth['field'])
    for tag,n in [('',16),('-cold',32)]:
        info=stage['log'][str(n)]
        if 'choices' not in info:
            out[str(n)]={'no_edit':True}
            continue
        spec=stage['arms']['live'+tag]['spec']
        chosen=np.array(spec['field'])
        cur,other=operands(goal['x'],spec['code'])
        u,v=operands(goal['x'],code)
        require(np.array_equal(true[u]^true[v],target),'reference')
        current=(chosen[cur]^chosen[other])!=target
        require(int(current.sum())==3072-grade['arms']['live'+tag][str(n)]['hits'],'execution')
        fixed=(chosen[u]^chosen[v])!=target
        correct=(true[cur]^true[other])!=target
        bank=[]
        for j,item in enumerate(info['candidates']):
            field=np.unpackbits(np.frombuffer(bytes.fromhex(info['net']['live']['fill'][j]),np.uint8))
            p,q=operands(goal['x'],item['code'])
            bank.append(int(((field[p]^field[q])!=target).sum()))
        observed=np.zeros((24,24),bool)
        measured=operands(t['x'][2:n],spec['code'])
        for addresses in measured:
            observed.ravel()[addresses.ravel()]=True
        close=np.lib.stride_tricks.sliding_window_view(np.pad(observed,3,mode='wrap'),(7,7)).any((2,3)).ravel()
        seen=observed.ravel()
        flags=(~seen[cur]).astype(int)+(~seen[other]).astype(int)
        far=~close[cur]|~close[other]
        positive=chosen[cur]!=chosen[other]
        near=1+(np.minimum((cur//24-other//24)%24,(other//24-cur//24)%24)**2+
                np.minimum((cur%24-other%24)%24,(other%24-cur%24)%24)**2<=4).astype(int)
        out[str(n)]=dict(wrong=int(current.sum()),reference_only=int(correct.sum()),field_only=int(fixed.sum()),
              best=min(bank),loss=bank,observed=int(seen.sum()),far=int((~close).sum()),
              remote=int(far.sum()),remote_wrong=int((far&current).sum()),
              false_changes=int((current&positive).sum()),missed_changes=int((current&~positive).sum()),
              counts=[int((flags==i).sum()) for i in range(3)],
              errors=[int((current&(flags==i)).sum()) for i in range(3)],
              nearby_false=int((current&positive&(near==2)&(flags==2)).sum()),
              nearby_miss=int((current&~positive&(near==2)&(flags==2)).sum()))
    return out


def run(b):
    tapes,learn,goals,ref,grades=[read(s) for s in ('tapes-'+b,'learn-'+b,'goals','plain-'+b,'grade-learn-'+b)]
    def unit(g,k):
        i=g,k
        r,c=measure(analyze,tapes[i],learn[i],goals[i],ref[i]['arms']['oracle']['spec'],grades[i])
        return dict(g=g,k=k,results=r,cost=c)
    archive('gap-'+b,unit)
    rows=read('gap-'+b)
    for law in ['Lag','Run']:
        d=[z['results']['16'] for (_,k),z in rows.items() if k==law]
        print(b,law,[sum(z[h] for z in d) for h in ('wrong','best','field_only','reference_only',
            'remote_wrong','false_changes','missed_changes','nearby_false','nearby_miss')],
            np.sum([z['errors'] for z in d],axis=0))


if __name__=='__main__':
    for b in BUYERS:
        run(b)
    from .practice import batch
    a,b,_=batch(0,0)
    print('four',patterns(a[:4],b[:4]))
    a,b,_=batch(520,0)
    print('held',patterns(a,b))
