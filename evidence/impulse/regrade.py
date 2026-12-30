"""Reconstruct every deployment with an independent history implementation."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,itertools,sys,json,base64,lzma
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from strata import host

def check(v):
    if not v:raise ValueError('audit mismatch')

def unpack(name):
    files=sorted(Path('.').glob(name+'[0-9][0-9].txt'))
    return [json.loads(line) for line in lzma.decompress(
        base64.b64decode(''.join(f.read_text() for f in files))).splitlines()]

def auditword(w,hit,rules):
    x=[int(a==hit) for a in w]
    c=[0,0,0]+x
    hist=[sum(c[j+i]*(4>>i) for i in range(3)) for j,b in enumerate(x) if b]
    return [sum(r[j] for j in hist) for r in rules]

def run(rows):
    counts=defaultdict(Counter)
    scores=defaultdict(Counter)
    work=defaultdict(Counter)
    checks=0
    seen={}
    for row in rows:
        h,k=row['h'],row['kind']
        spec,polarity=host.group(h)[k]
        c=counts[k]
        g=row['graphs']
        rec=row['receipt']
        start,_,later=host.public(h)
        check(len(rec)==32 and [r['question'] for r in rec[:8]]==start)
        check([r['question'] for r in rec[16:]]==later)
        check(len({tuple(r['question']) for r in rec})==32)
        check(all(len(r['question'])==32 and r['raw']==host.read(spec,polarity,r['question']) for r in rec))
        if k=='dose':seen[h]=rec
        if k=='recovery':
            check(rec[:9]==seen[h][:9] and rec[9]['before']==seen[h][9]['before'] and rec[9]['question']==seen[h][9]['question'])
            check(rec[9]['raw']!=seen[h][9]['raw'])
        anchor=row['anchor']
        check(host.read(spec,0,[anchor]+[192]*31)==1)
        rules=[(1,)+v for v in itertools.product((0,1),repeat=7)]
        ids=list(range(128))
        for line in rec[9:row['n']]:
            p=line['before']
            check(ids==p['alive'] and set(line['question'])<={anchor,192})
            reply=64-line['raw'] if polarity else line['raw']
            pred=auditword(line['question'],anchor,[rules[j] for j in ids])
            check(pred==p['forecasts'])
            ids=[j for j,v in zip(ids,pred,strict=True) if v==reply]
        check(len(ids)==1)
        rule=rules[ids[0]]
        check(rule==((1,0)*4 if k=='recovery' else (1,)*8))
        for hist in range(8):
            state=0
            for shift in (2,1,0):state=row['m'][state][(hist>>shift)&1]
            check(row['m'][state][2]==rule[hist])
        for line in rec[row['n']:16]:
            p=line['before']
            check(np.bincount(p['predictions'],minlength=33).tolist()==p['hist'])
        c.update(cases=1,sites=row['missedSites'],states=len(row['m']),calibration=row['n']-8,
                 exactFit=int(row['info']['live']['states'][-1][2]==0),
                 coldFit=int(row['info']['pooled32']['states'][-1][2]==0))
        for label,v in row['info'].items():work[label].update(v['cost'])
        check(row['info']['live']['cost']['hypotheses']==row['info']['pooled16']['cost']['hypotheses'])
        check(row['info']['reopen']['cost']['hypotheses']==row['info']['pooled32']['cost']['hypotheses'])
        q=host.goals(h)
        y=np.array([host.read(spec,polarity,w) for w in q])
        check(g['live']==row['locked']==g['restore'])
        for name,raw in g.items():
            mask=json.loads(raw)['nodes'][1][2]
            x=np.asarray(mask,dtype=np.int16)[np.array(q)]
            if k=='recovery' and name not in ('cut','old','replay','frozen'):
                x[:,1:]=x[:,1:]*(1-x[:,:-1])
            pred=x.sum(1)
            if polarity:pred=64-pred
            z=np.abs(y-pred).reshape(2,512)
            for n in ([32] if name in ('reopen','pooled32') else [16,32]):
                r=row['scores'][name+str(n)]
                check(hashlib.sha256(pred.astype('<i2').tobytes()).hexdigest()==r['digest'])
                check((z==0).sum(1).tolist()==r['correct'] and z.sum(1).tolist()==r['ae'])
                for j in (0,1):
                    scores[name+'@'+str(n)][k,j]+=r['correct'][j]
                    scores[name+'@'+str(n)][k,j+2]+=r['ae'][j]
                checks+=1
    print('scores reconstructed',checks)
    for k,c in counts.items():print(k,dict(c))
    print('order per kind: exact uniform, exact walks, absolute error uniform, absolute error walks')
    for name,v in scores.items():print(name, ' | '.join(' '.join(str(v[k,j]) for j in range(4)) for k in host.KINDS))
    for name,v in work.items():print(name,dict(v))
if __name__=='__main__':
    rows=unpack('grades')
    check([(r['h'],r['kind']) for r in rows]==[(h,k) for h in range(83101,83109) for k in host.KINDS])
    run(rows)
