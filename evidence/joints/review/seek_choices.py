"""Public chronology replay, independent utility and matched-prefix alternatives."""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import seek_math as m
else:
    import seek_math as m
s,h,require=m.s,m.h,m.require


def binary(menu,posterior):
    # A byte-level replay in the original operation order only for
    # commitments and the last-place rule. See m.forecast for the
    # conditional-mean calculation independent of this path.
    q=posterior@m.pol.PRICES
    slope=q[:,1]-q[:,0]
    p=q[:,0].sum()+menu.bits@slope
    B=menu.ids.T.copy()
    mu=B@posterior.sum(1)
    joint=menu.bits@(B*slope).T+B@q[:,0]
    delta=joint-p[:,None]*mu
    return p,(delta*delta).mean(axis=1)/(p*(1-p)),float(np.mean(mu*(1-mu)))


def charge(folder,b,menu,rows):
    setup=[]
    for tag in ('tapes','replay'):
        q=json.loads((folder/f'{tag}-{b}-setup.json').read_bytes())
        costs=dict(tested=menu.info['initial'],proposals=menu.size,words=menu.info['menu'],
                   basis=menu.basis,structures=m.M,bytes=m.allowed().nbytes+
                   menu.ids.nbytes+menu.bits.nbytes)
        require(q and all(r['detail']==costs for r in q),'menu setup')
        setup.append(dict(count=len(q),**h.timing(r['cost'] for r in q)))
    replay=h.read(folder,'replay',b)
    for key,row in rows.items():
        other=replay[key]
        require(other['within'] is h.eligible(other['cost']) and
                all(row[k]==other[k] for k in ('bill','practice','sha')),'recorded replay')
    paid=h.acquisition(rows)
    return dict(setup=setup,acquisition=paid,replay=h.timing(v['cost'] for v in replay.values()),
                replay_sha=s.sha(list(replay.values())))


def pin(menu,weights,group,history):
    return tuple(tuple(w) for w in weights),group,tuple(sorted(history))


def decisions(menu,row,trained,owner,cache):
    x,y=h.check_tape(row)
    require(row['practice']==s.sha(trained) and trained['h']==row['g']-s.GROUPS.start,
            'training source')
    priors=m.priors(trained['priors'])
    selected=menu.encode(x)
    clean=menu.bits[selected]
    w=np.repeat((priors[:,m.INDEX]/18)[:,:,None],18,axis=2)
    counts=np.zeros(m.M,np.int32)
    paid=0
    history=[]
    events=[]
    checkpoints={}
    peaks=np.zeros(3)
    boundaries=Counter()
    for j,e in enumerate(row['data']['events']):
        require(e['index']==selected[j] and e['options']==menu.size,'chosen word')
        require(e['state']==s.sha(w[owner].tobytes()),'current state')
        counts_now=(j,paid,counts)
        cache_key=pin(menu,priors,trained['h'],history)
        if cache_key in cache:
            p,gain,v=cache[cache_key]
        else:
            p,gain,v=m.forecast(menu,priors,counts_now)
            if j<9:
                cache[cache_key]=(p,gain,v)
        picks=[]
        actual=[]
        for i,policy in enumerate(m.ARMS):
            a,b,c=binary(menu,w[i])
            peaks=np.maximum(peaks,[np.max(abs(a-p[i])),np.max(abs(b-gain[i])),abs(c-v[i])])
            order=np.round(b,13)
            proposal=j if j<2 else int(order.argmax())
            naive=j if j<2 else int(np.round(gain[i],13).argmax())
            if proposal!=naive:
                require(abs(gain[i,naive]-gain[i,proposal])<2.e-13,'rank')
                boundaries[policy]+=1
            picks.append(proposal)
            if i==owner:
                require(s.sha(a.tobytes()+b.tobytes())==e['proposals'],'array commitment')
                require((e['p'],e['gain'],e['risk'])==(float(a[proposal]),float(b[proposal]),c)
                         and e['index']==proposal,'bitwise prior')
                actual=[float(c),float(b[proposal]),float(a[proposal])]
        require(picks[owner]==selected[j],'policy')
        events.append((picks,actual,float(gain[owner].max())))
        idx=clean[j].astype(int)
        rates=m.pol.PRICES.T[idx]
        history.append((selected[j],y[j]))
        counts+=idx*(33+y[j])
        paid+=y[j]
        for u in w:
            u*=rates if y[j] else 1-rates
            u/=u.sum()
        if j+1 in (16,32):
            shape,uncertainty=m.terminal(menu,priors,(j+1,paid,counts))
            require(abs(w.sum(2)-shape).max()<1e-12,'terminal weights')
            checkpoints[j+1]=[float(u) for u in uncertainty]
    require(s.sha(w[owner].tobytes())==row['data']['terminal'],'terminal state')
    require(np.max(peaks)<1e-12,'independent gains')
    return events,checkpoints,peaks,boundaries


def review(folder,buyer,menu):
    j=m.ARMS.index(buyer)
    tapes=h.read(folder,'tapes',buyer)
    work=charge(folder,buyer,menu,tapes)
    training=json.loads((folder/'learning.json').read_bytes())
    counters={b:{law:[0,0] for law in s.LAWS} for b in m.ARMS if b!=buyer}
    limits=[]
    states=[]
    changes=[]
    maximum=np.zeros(3)
    same_budget=Counter()
    cache={}
    for (g,k),r in tapes.items():
        data,u,peaks,edges=decisions(menu,r,training[g-s.GROUPS.start],j,cache)
        maximum=np.maximum(maximum,peaks)
        same_budget+=edges
        ids=[d[0] for d in data]
        changes.append([g,k,ids])
        for i,name in enumerate(m.ARMS):
            if i!=j:
                for z,n in enumerate((16,32)):
                    counters[name][k][z]+=sum(int(v[i]!=v[j]) for v in ids[:n])
        # Offline evaluation only. No truth or goal data enter decisions.
        env=s.site(g,k)
        truth=m.line.WORLD.index((bool(env.shift),list(env.masks)))
        obs=r['data']['x']
        pattern=menu.bits[menu.encode(obs)]
        co=np.cumprod(pattern==pattern[:,truth,None],axis=0)
        for n in (16,32):
            equal=int(co[n-1].sum())
            require(equal>0,'structural support')
            actual_risk=u[n][j]
            limits.append([g,k,n,u[n],equal])
            fit=np.array([d[1] for d in data[:n]])
            measured=np.asarray(r['data']['y'][:n])
            states.append([g,k,n,actual_risk,float(sum(fit[:,1])),
                float(np.square(fit[:,2]-measured).mean()),equal])
    table={}
    for other,classes in counters.items():
        a,b=map(sum,zip(*classes.values()))
        table[other]=dict(by_law=classes,through16=a,through32=b,late=b-a)
    grouped={}
    for law in s.LAWS:
        grouped[law]={}
        for n in (16,32):
            group=[q[3:] for q in states if q[1:3]==[law,n]]
            require(len(group)==8,'cluster size')
            risk,gains,brier,aliases=zip(*group)
            grouped[law][str(n)]=dict(risk=sum(risk)/8,gains=sum(gains)/8,
                brier=sum(brier)/8,clean_matches=list(aliases),ambiguous=sum(v>1 for v in aliases))
    return dict(work=work,changes=table,trajectories=s.sha(changes),checkpoints=s.sha(limits),
                decisions=40*32,rankings=40*32*4,entries=40*32*4*menu.size,
                max_error=maximum.tolist(),boundary=same_budget,summary=grouped)


if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('joints')
    bank=m.Menu()
    print(s.canonical(dict(menu=bank.info,order=m.ARMS,buyers={
       b:review(root,b,bank) for b in sys.argv[2:] or m.ARMS})).decode())
