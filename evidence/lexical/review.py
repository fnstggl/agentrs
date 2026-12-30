"""Cross-check every acquired distinction on the Python graph interpreter."""
import hashlib,json
from collections import Counter
from second import MODES,path,cases,tape,require,panel
from audit import Program,HERE
from replay import stable as legacy

def stable(x):
    r=legacy(x)
    for k in ("base","fresh"):
        for entry in r.get(k,{}).values():
            entry.pop("cpu",None)
            entry.pop("groupCPU",None)
    return r


def reach(m,w):
    s=m.initial
    for x in w:
        s,_=m.step(s,int(x))
    return s


def replay():
    for name,b,f in cases():
        for mode in MODES:
            expected=json.loads(path(name,b,mode).read_text())
            r=panel.run(mode,b,f,'port2.js')
            require(stable(expected)==stable(r))
        print(name,b,len(MODES),'matched',flush=True)


def certify(name,b,r):
    lock=r['lock']
    require(r['host']['sha16']==hashlib.sha256(json.dumps(lock,sort_keys=True).encode()).hexdigest())
    proof=[e['proof'] for e in r['log'] if e['proof']]
    for v in [lock,r['revised']]:
        g=Program.load(v['raw'])
        for q in proof:
            require(reach(g,q['p'])!=reach(g,q['q']))
            for k,a in [('p','observed'),('q','prior')]:
                require(g.run(list(map(int,q[k]+q['x'])))[-1]==int(q[a]))
    if lock.get('target'):
        g=Program.load(lock['target'])
        q=lock['proof']
        require(q in proof and reach(g,q['p'])==reach(g,q['q']))
        raw,cut=map(json.loads,(lock['raw'],lock['target']))
        # Only change the single destination, keeping the emission table.
        a,z=[next(op[2] for op in m['nodes'] if op[0]=='gather') for m in [raw,cut]]
        require([i for i,(x,y) in enumerate(zip(a,z,strict=True)) if x!=y]==[lock['key']])
        z[lock['key']]=a[lock['key']]
        require(raw==cut)
    return len(proof)


def summary():
    grades=list(map(json.loads,(HERE/'grades2.jsonl').read_text().splitlines()))
    require(len(grades)==len(set(tuple(r[:4]) for r in grades)))
    print('scheduled',len(grades),'deployed',sum(r[7]!=None for r in grades))
    for name in ('csv','shell','keep','relabel'):
        print(name)
        entries={(b,n,m):r for r in grades for k,b,n,m in [r[:4]] if k==name}
        for n in (16,32):
            src={b for b,t,m in entries if t==n and m=='target'}
            for b in range(4,8):
                live=entries[b,n,'primary']
                for a in ('sham','restore'):
                    require(entries[b,n,a][4:7]==live[4:7])
                require(entries[b,n,'restore'][7]==live[7])
            for mode in dict.fromkeys(m for b,t,m in entries if t==n):
                cell=[v for (b,t,m),v in entries.items() if t==n and m==mode]
                require(len(cell)==4 or mode=='target')
                print(n,mode,sum(v[5] for v in cell),sum(v[6] for v in cell),
                      sum(v[7]!=None for v in cell),sum(v[8] for v in cell))
            print(n,'target subset intact',sum(entries[b,n,'primary'][5] for b in src))
        for mode in MODES:
            rec=[json.loads(path(name,b,mode).read_text()) for b in range(4,8)]
            c=sum(certify(name,4+i,r) for i,r in enumerate(rec))
            s=[q for r in rec for q in r['log'] if q.get('at')!=None]
            print(mode,'probes',len(s),'target errors',sum(q['predictions'][0][q['at']]!=q['y'][q['at']] for q in s),
                  'certified',c,'CPU us',sum(sum(r['cpu16'].values())+sum(r['cpuExtra'].values()) for r in rec),
                  'failed merges',sum(r['revised']['work']['rejected'] for r in rec))
            if mode=='primary':
                print('cold CPU us at 16/32',*(sum(sum(r[k]['cold']['cpu'].values()) for r in rec) for k in ('base','fresh')))
                print('cold equivalent bytes at 16/32',*(sum(r[k]['cold']['raw']==r[j]['raw'] for r in rec) for k,j in [('base','lock'),('fresh','revised')]))


if __name__=='__main__':
    import sys
    replay() if sys.argv[1]=='replay' else summary()
