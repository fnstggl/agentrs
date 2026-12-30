import hashlib,json,time
from induced import *
from discover import discover
from lessons import donors
from learning import *
from source import challenge,suffix_witness

def sha(vm):return hashlib.sha256(vm.dump().encode()).hexdigest()

def train():
    report=discover(donors())
    ps=graphs(invent(report))
    # Only the exact patterns actually matched during practice that
    # admit a repeated update. No held-out map and reducer combination.
    practiced=graphs([r['factor'] for r in report if r['factor'] in invent(report)])
    w,blind=practice(practiced)
    return report,ps,w,blind

def restricted(b,ids,lab,w,allowed):
    f,_,_=b.data(ids,lab)
    return int(allowed[w.predict(f)[allowed].argmax()])

def trial(report,ps,w,blind,index):
    rng=np.random.default_rng(87100+index)
    x=offers(rng,64,2,5)
    short=offers(rng,64,2,5)
    long=offers(rng,128,6,16)
    current=index%18
    flip=index//18
    oracle=challenge(x+short+long)
    labels=oracle[current]^flip
    y=labels[:64];truth=labels[64:]
    b=Bank(x,ps)
    slots=values(short+long,ps)[0]
    reindexed=sorted(frozen())
    assert ps==reindexed
    allow_del=[i for i,p in enumerate(ps) if p in graphs(invent(report,0))]
    allow_seen=[i for i,p in enumerate(ps) if p[:3] in [r['factor'] for r in report]]
    assert np.any(np.all(slots==oracle[current,64:],axis=1))
    for policy in ['planned','blind','split','passive']:
        tic=time.process_time()
        paid=[]
        def read(a):
            assert 0<=a<64 and a not in paid
            paid.append(a)
            return int(y[a])
        t,path=investigate(b,w,blind,policy,read)
        assert t==paid
        wall=time.process_time()-tic
        label16=y[t]
        j,heads=choose(b,t,label16,w)
        assert j==path[-1][-1]
        ids=np.array(t)
        locked={'live':j}
        stops={}
        if policy=='planned':
            for fee in [0,.01]:
                count=next((i+8 for i,l in enumerate(path) if l[2][-1]<=fee),16)
                k,h=choose(b,t[:count],label16[:count],w)
                stops[str(fee)]=[count,int((h[k,slots[k,64:]]==truth[64:]).sum())]
            wrong=ps[j]
            if wrong[0]==report[0]['factor'][0]:
                wrong=(report[3]['factor'][0],*wrong[1:])
            locked.update(early=path[0][0],replay=choose(b,t[:8]*2,np.tile(label16[:8],2),w)[0],
                opposite=choose(b,t,np.r_[label16[:8],1-label16[8:]],w)[0],
                wrong_fragment=ps.index(wrong),deleted=restricted(b,t,label16,w,allow_del),
                fragments_only=restricted(b,t,label16,w,allow_seen),
                reverse=choose(b,t[::-1],label16[::-1],w)[0],
                complete_fixed=choose(Bank(x,reindexed),t,label16,w)[0],
                empirical=int(b.data(t,label16)[0][:,0].argmax()),
                random=int(rng.integers(len(ps))))
            # Same 16 observed labels in the final fit, perturbed feedback only.
            last=path[-1]
            locked['opposite_last']=last[2][2+1-last[3]]
        # Lock every primary arm and hash the serialized representation
        # before buying the passive extension.
        hashes={name:sha(machine(ps[k])) for name,k in locked.items()}
        extra=sorted(set(range(64))-set(t))[:16]
        for a in extra:read(a)
        assert len(paid)==32
        scores={};fresh={};fits={}
        for n in (8,16,32):
            ix=paid[:n];z=y[ix]
            h=fit(b.s,ix,z)
            cold=Bank(x,sorted(frozen()))
            restart=choose(cold,ix,z,w)[0]
            if n==16:assert restart==j
            fresh[n]=restart
            forms=dict(locked) if n>=16 else {'live':path[0][0]}
            forms['restart']=restart
            used={}
            def assess(out):return [int((out[:64]==truth[:64]).sum()),int((out[64:]==truth[64:]).sum())]
            for key,k in forms.items():used[key]=assess(h[k,slots[k]])
            # Privileged competitor knows the three functions, but neither
            # the bindings, chosen function nor polarity. Rank only on paid rows.
            lib=oracle[:,:64]
            hh=fit(lib,ix,z)
            pr=use(lib,hh)
            winners=np.flatnonzero((pr[:,ix]==z).sum(1)==(pr[:,ix]==z).sum(1).max())
            out=use(oracle[:,64:],hh)
            used['informed']=assess(out[winners[0]])
            used['informed_vote']=assess((out[winners].mean(0)>.5).astype(int))
            scores[n]=used
            fits[n]=h[forms['live']].tolist()
        yield dict(index=index,policy=policy,paid=paid,parts=[sum(4*len(x[a]) for a in paid[:n]) for n in [8,16,32]],
                path=path,locked=locked,hashes=hashes,heads=fits,fresh=fresh,counts=scores,stop=stops,
                acquisition_cpu=wall)

if __name__=='__main__':
    tic=time.process_time()
    report,ps,w,blind=train()
    print(json.dumps(dict(writer=w.w.tolist(),blind=blind.w.tolist(),grammar=len(ps),
                          training_cpu=time.process_time()-tic)),flush=True)
    print(json.dumps(dict(witness=suffix_witness())),flush=True)
    for i in range(36):
        for result in trial(report,ps,w,blind,i):
            print(json.dumps(result,separators=(',',':')),flush=True)
