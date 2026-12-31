"""Independent deployment, prefix, calibration, resource and fresh-quality readback."""
from collections import Counter,defaultdict
import json
import numpy as np
if __package__:
    from .read_motion import (BASE,archive,args,device,eligible,exercise,jobs,machine,
                              require,sha,trajectory,verify)
else:
    from read_motion import (BASE,archive,args,device,eligible,exercise,jobs,machine,
                             require,sha,trajectory,verify)

METHODS=('old','library','random','posterior','minimum','identity')
BASELINE=[0,[BASE]*6]


def calibrate(sensor,y):
    hits=np.bincount((np.asarray(y)-sensor[:len(y)])%7,minlength=7)
    return int(hits.argmax()),hits.tolist()


def scored(t,candidate,n,measured,field,gold,z):
    head,hits=calibrate(measured,t['y'][:n])
    prediction=(field+head)%7
    periods=np.split((prediction==gold),2)
    scores=[int(np.count_nonzero(a)) for a in periods]
    ok=t['ok'] and eligible(candidate['cost'],z['fee'])
    expected=dict(feature=sha(field.astype('u1').tobytes()),prediction=prediction.astype('u1').tobytes().hex(),
                  artifact=candidate['sha'],head=head,hits=hits,ok=ok,strata=scores,
                  prefix=sha([t['x'][:n],t['y'][:n]]),q=sum(scores)/256 if ok else 0.)
    eligible(z['execution'])
    for k,v in expected.items():
        require(z[k]==v,k)
    return sum(scores) if ok else 0


def cost(err):
    return int(np.abs(err).sum()+4*np.count_nonzero(err))


def base_check(t,b,start):
    suf='-cold' if start==32 else ''
    v={m:b[m+suf] for m in METHODS}
    code=(t['y'][0]-2)%7
    actual=(np.array(t['y'][:start])-code)%7
    def loss(spec):
        return cost(trajectory(spec,t['x'][:start])[0][:,-1]-actual)
    e=loss(BASELINE)
    bypass=(not e and code<=1)
    require(v['old']['spec']==BASELINE)
    for s,z in v.items():
        a=z['work']
        require((a['base'],a['direct'],a['offset'])==(e,bypass,code))
        if bypass:
            require(z['spec']==BASELINE)
        elif s in ('library','random','minimum'):
            require(loss(z['spec'])==a['best']<=e)
            require(a['n']==(6144 if s=='library' else 69120))
    p=v['posterior']['work']
    require(p==v['minimum']['work']==v['identity']['work'])
    require(p['minimum']==v['minimum']['spec'])
    if not bypass:
        require(len(p['steps'])==7)
        for i,step in enumerate(p['steps']):
            require(step['beta']==2.**(i-2) and len(step['accepted'])==3)
            require(all(0<=j<=3072 for j in step['accepted']) and
                    all(0<j<=256 for j in step['distinct']))
        require(abs(sum(p['forecast']['mode'])-1)<1e-12)
        index=p['forecast']['choice']
        if index==0:
            require(v['posterior']['spec']==p['minimum'])
        else:
            require(0<index<=768 and v['posterior']['spec'][0]==(index-1)//256)
    return int(bypass)


def audit(root,name):
    stage,d=name.split('-',1)
    summary=Counter()
    totals=defaultdict(lambda:[0,0,0,0,0])
    maxcpu=maxrss=maxcharge=0
    seal=[]
    buyers=archive(root,'buy-'+d)
    fits=archive(root,name)
    grades=archive(root,'grade-'+name)
    for t,b,r in zip(buyers,fits,grades):
        verify(t,d)
        require(t['sha']==b['sha']==r['sha'])
        eligible(r['cost'])
        g,k=t['g'],t['k']
        truth,offset=device(g,k)
        field=jobs(g)
        y=[(trajectory(truth,x)[0][:,-1]+offset)%7 for x in field]
        require(sha([[a.tolist(),q.tolist()] for a,q in zip(field,y)])==r['goals'])
        gold=np.concatenate(y)
        ex=r['extras']
        require(set(ex)==({'oracle'} if stage=='base' else set()))
        if stage=='base':
            require(ex['oracle']['spec']==truth)
            require(set(b['arms'])=={m+s for m in METHODS for s in ('','-cold')})
            require(b['audit']=='posterior')
            for n in (16,32):
                if base_check(t,b['arms'],n):
                    summary['bypass']+=1
                    summary['changed_bypass']+=int(k not in ('Keep','Code'))
        releases=b['arms']|ex
        require(len(releases)==len(b['arms'])+len(ex) and set(releases)==set(r['arms']))
        visited={}
        for m,v in releases.items():
            finish=32 if m.endswith('-cold') else 16
            if m not in ex:
                require(sha([t['x'][:finish],t['y'][:finish]])==v['prefix'])
            if m.startswith('identity'):
                other=m.replace('identity',b['audit'])
                require(releases[other]['raw']==v['raw'])
            slots=r['arms'][m]
            require(set(slots)==({'16','32'} if finish==16 else {'32'}))
            vm=machine(v)
            if v['sha'] not in visited:
                measured=exercise(vm,v['spec'],t['x'])
                fresh=np.concatenate([exercise(vm,v['spec'],x) for x in field])
                visited[v['sha']]=measured,fresh
            measured,fresh=visited[v['sha']]
            maxcharge=max(maxcharge,v['charge'])
            summary['artifacts']+=1
            if finish==16:
                summary['refit_changes']+=int(slots['16']['head']!=slots['32']['head'])
            for size,z in slots.items():
                score=scored(t,v,int(size),measured,fresh,gold,z)
                if m=='oracle':
                    require(z['head']==offset and score==256)
                if m.startswith('identity'):
                    reference=r['arms'][other][size]
                    require(all(z[w]==reference[w] for w in ('head','feature','prediction','artifact','hits')))
                summary['ineligible']+=int(not z['ok'])
                summary['grades']+=1
                maxcpu=max(maxcpu,v['cost']['cpu']+z['fee']['cpu'])
                maxrss=max(maxrss,v['cost']['kib'],z['fee']['kib'])
                if k in ('Keep','Code'):
                    summary['control_imperfect']+=int(score<256)
                else:
                    a=totals[f'{k} {m} {size}']
                    for i,num in enumerate((score,int(score==256),int(v['spec']==truth),
                                            int(v['spec'][0]==truth[0]),int(z['head']!=offset))):
                        a[i]+=num
                seal.append([g,k,m,size,v['sha'],z['head'],z['q']])
    return dict(counts=dict(summary),charge=maxcharge,fit_plus_head=maxcpu,peak_kib=maxrss,
                totals=dict(totals),seal=sha(seal))


if __name__=='__main__':
    a=args()
    print(json.dumps({name:audit(a.root,name) for name in a.names},sort_keys=True,separators=(',',':')))
