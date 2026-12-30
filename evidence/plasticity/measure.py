"""Reconstruct all counterfactuals, acquired labels and tests without native code."""
from verify import simulate,refit,unpack
import json,sys
from collections import Counter
import numpy as np

def rival(genome,sign,w):
    result=[]
    for word in w:
        last=[0]*13
        stream=[]
        for x in word:
            buf=[x,0,1,4,8]
            for j in range(0,24,3):
                op,a,b=genome[j:j+3]
                v=last[a-13] if a>=13 else buf[a]
                z=last[b-13] if b>=13 else buf[b]
                buf.append((min(v,z),max(v,z),min(8,v+z),max(0,v-z),(v+z)//2)[op])
            last=buf
            stream.append(buf[-1] if sign==1 else 8-buf[-1])
        result.append(stream)
    return result

def raw(seed,phase,j):
    a=np.random.default_rng(997*seed+phase).integers(0,9,size=(12,2,14),dtype=np.int32)[j].tolist()
    if 2<=j<4:return [[int(x>=5)*8 for x in w] for w in a]
    if 4<=j<6:return [[w[k//2*2] for k in range(14)] for w in a]
    if 6<=j<8:return [w[:2]+[0]*12 for w in a]
    if 8<=j<10:return [a[0],a[1][:4]+a[0][4:]]
    if j>=10:return [[w[0]]*7+[w[7]]*7 for w in a]
    return a

def validate(r,c):
    a=np.random.default_rng(r['seed']).integers(0,9,size=(96,14),dtype=np.int32)
    a[:8]=0
    teacher=r['teacher']
    y=simulate(teacher,a)
    memo={}
    def score(k,g,x,z):
        if k=='cut':
            g=[1 if i%3 and v>=13 else v for i,v in enumerate(g)]
        pre=simulate(g,x)
        f=refit(pre,z)
        sign=1 if np.array_equal(pre,f) else -1
        if tuple(g) not in memo:memo[tuple(g)]=simulate(g,a[32:])
        v=memo[tuple(g)]
        right=(v if sign==1 else 8-v)==y[32:]
        assert [int(right.sum()),int(right.all(1).sum())]==r['scores'][k]
        c['scores']+=1
    for k,m in r['policies'].items():
        x=a[:16].copy()
        z=y[:16].copy()
        stopped=k=='passive'
        for j,e in enumerate(m['events'][:4]):
            u=8+2*j
            if not stopped:
                opt=e['choice']
                assert opt==int(np.argmax(e['value']))
                question=raw(r['seed'],j,opt)
                for gene,info,resp in zip(e['beam'],e['fit'],e['pred'],strict=True):
                    assert rival(gene,info[4],question)==resp
                    c['rivals']+=1
                stopped=e['stop']
                if not stopped:x[u:u+2]=question
            assert x[u:u+2].tolist()==e['word']
            z[u:u+2]=e['reply']
            c['pairs']+=1
        assert np.array_equal(z,simulate(teacher,x))
        g=m['events'][-1]['beam'][0]
        score(k,g,x,z)
        if k=='live':
            xx=np.vstack((x,a[16:32]))
            yy=np.vstack((z,y[16:32]))
            for key in ('cut','sham','restore'):score(key,g,x,z)
            score('locked32',g,xx,yy)
    for k,m in r['solvers'].items():
        n,g,info,bill=m['events'][-1]
        if k=='replay':n=16
        score(k,g,xx[:n],yy[:n])
        score(k+'refit',g,xx[:n] if k=='replay' else xx, yy[:n] if k=='replay' else yy)
    assert r['digest']['live']==r['digest']['restore']==r['digest']['identity']
    assert r['scores']['sham']==r['scores']['live']
    c['exports']+=r['deployments']

def data(key='panel'):
    rawdata=open(key,'rb').read() if key.endswith('.jsonl') else unpack(key)
    return list(map(json.loads,rawdata.splitlines()))

def report(rows):
    assert [r['seed'] for r in rows]==list(range(671930,671994))
    live=np.array([r['scores']['live'][0]/896 for r in rows])
    print('arm hits/57344 pct complete64 fees_count net_pct proposals ticks forecast_ticks cpu_s')
    for k in rows[0]['scores']:
        if k.endswith('refit'):continue
        hits=np.array([r['scores'][k][0] for r in rows])
        fees=cpu=ticks=extra=proposals=0
        for r in rows:
            logs=r['policies']|r['solvers']
            if k not in logs:continue
            cpu+=logs[k]['cpu']
            for e in logs[k]['events']:
                if isinstance(e,dict):
                    extra+=e.get('charged',0)
                    fees+=int(e.get('stop',True)==False)
                    bill=e['bill']
                else:bill=e[-1]
                proposals+=sum(bill[:6])
                ticks+=bill[14]
        print(k,hits.sum(),round(hits.mean()/8.96,3),int((hits==896).sum()),fees,
              round(100*(hits.mean()/896-.002*fees/64),3),proposals,ticks,extra,round(cpu,4))
    for k in ('blind','sever','coverage','disagree','uniform','pooled','all32','double16','double32'):
        delta=live-np.array([r['scores'][k][0]/896 for r in rows])
        ci=np.quantile(np.random.default_rng(9013).choice(delta,(20000,64)).mean(1),[.025,.975])
        print('live minus',k,'pp',round(100*delta.mean(),3),np.round(100*ci,3).tolist(),'wins ties losses',int((delta>0).sum()),int((delta==0).sum()),int((delta<0).sum()))
    for k in ('blind','sever','passive'):
        def tape(r,i):return [e['word'] for e in r['policies'][i]['events'][:4]]
        print('different live tapes vs',k,sum(tape(r,k)!=tape(r,'live') for r in rows))
    print('scores changed by later refit',sum(r['scores'][k]!=r['scores'][k+'refit'] for r in rows for k in r['solvers']))
if __name__=='__main__':
    rows=data(sys.argv[1])
    c=Counter()
    for r in rows:validate(r,c)
    print(dict(c))
    report(rows)
