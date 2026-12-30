"""Independent late twin check. Uses prior review code only, excluding binary selection."""
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path
import base64
import json
import lzma
import sys
import numpy as np

if __package__:
    from . import twins as t, neural_review as neural, deployed
else:
    import twins as t, neural_review as neural, deployed

r,f = t.r,t.f
check = f.check
trained = neural.t
AUX = ('replay','neutral','suppress','mutate')
BASE = ('conditional','integer','pooled','separate')


@lru_cache(1)
def practice():
    raw = trained.responses(trained.library())
    return raw,(raw/trained.SCALE).astype(np.float32)


def model(group,public):
    if public:
        raw,matrix = practice()
        probes,answers,_ = trained.regenerate(group,0,10000,raw)
        net,adam = trained.initial(group,'live')
        for j in range(400):
            trained.step(net,adam,dict(keys=probes,ys=answers),j,matrix,'live')
    else:
        net = trained.Reader(**trained.net_config('live'))
        net.load_state_dict(trained.load('live',group,10000)[0]['weights'])
    digest = trained.checksum(net.state_dict())
    check(digest==trained.archive()['live',group,10000]['hash'],'model')
    return net.eval()


def sparse(x,y,ids,p):
    a = x[:,ids]
    norm = np.linalg.norm(a,axis=0)
    active = []
    w = np.array([])
    for _ in range(48):
        error = y-a[:,active]@w if active else y
        scores = (a.T@error)*(.05+p[ids])/norm
        scores[active] = -np.inf
        j = int(scores.argmax())
        if scores[j]<1e-9 or len(active)==16:
            break
        active.append(j)
        w = np.r_[w,0.]
        while active:
            block = a[:,active]
            q = np.linalg.solve(block.T@block+.0001*np.eye(len(active)),block.T@y)
            drop = q<=0
            if not drop.any():
                w = q
                break
            step = min(w[drop]/np.maximum(1e-16,w[drop]-q[drop]))
            w += step*(q-w)
            active = [j for j,a0 in zip(active,w) if a0>1e-10]
            w = w[w>1e-10]
    return [[int(j),float(v)] for j,v in zip(ids[active],w) if v>1e-9] or [[568,1.]]


def projection(x,y,p,pooled=False):
    if np.max(np.abs(x[:,568]-y))<=.000501:
        return [[568,1.]]
    public = neural.reference()[0]
    if pooled:
        bank = [neural.nonnegative(np.vstack([a*x,public]),np.r_[a*y,public@p])
                for a in (1.,4.,16.)]
        bank += [sparse(x,y,r.indices(k),p) for k in t.KINDS]
        def risk(spec):
            w = r.vector(spec)
            return 12*np.mean((x@w-y)**2)+np.mean((public@(w-p))**2)
        return min(bank,key=risk)
    ids = r.indices('snap' if p[:468].sum()>=.5 else 'slide')
    restricted = p[ids]/p[ids].sum()
    response = np.r_[4*y,public[:,ids]@restricted]
    return r.solve(np.vstack((4*x,public)),response,ids,1e-5,True)


def conditions(data,name):
    if name=='neutral':
        return data[:16]+8*data[:2]
    if name=='replay':
        return 2*data[:16]
    if name=='suppress':
        return data[:24]
    if name=='mutate':
        return [[w,y if i<24 else 1000-y] for i,(w,y) in enumerate(data)]
    return data


def inspect(row,net):
    g,k,twin,early = [row[q] for q in ('group','kind','twin','early')]
    words = t.schedule(early)
    laws = t.devices(g,k)
    actual = laws[twin]
    paid = f.values(words)
    a,b = [r.readings(law,paid).tolist() for law in laws]
    first = next((i for i in range(1,33) if a[i-1]!=b[i-1]),None)
    labels = (a,b)[twin]
    data = [[w,y] for w,y in zip(words,labels)]
    check(row['paid']==data and row['charge']==32*14 and row['first']==first,'receipts')
    held = t.held(g)
    goal = r.readings(actual,held).tolist()
    specs = dict(reference=[[i,float(f.SCALE[i]*w)] for i,w in actual[0]])
    for n in (16,32):
        subset = data[:n]
        suffix = '' if n==16 else '32'
        for key in BASE+(AUX if n==32 else ()):
            tag = key+suffix
            bill = row['bills'][tag]
            check(0<bill['words']<=10**7,'allowance')
            if key=='integer':
                check(deployed.meter(bill,paid[:n],np.array(labels[:n]))==bill['words'],'meter')
                specs[tag] = row['specs'][tag]
                continue
            chosen = conditions(subset,key)
            check(r.sha(chosen)==bill['input'],'selection prefix')
            x,y = neural.decode(chosen)
            if key in ('pooled','separate'):
                expected = x.size+2*128*569+312*(len(x)+128)
            else:
                expected = x.size+128*569+52*(len(x)+128)
            check(expected==bill['words'],'projection work')
            if key=='separate':
                specs[tag] = r.fit(x,y,None,'separate')
            else:
                p = neural.estimate(net,x,y)
                check(sha256(p.tobytes()).hexdigest()==bill['posterior'],'posterior')
                specs[tag] = projection(x,y,p,key=='pooled')
            check(specs[tag]==row['specs'][tag],f'selected {tag}')
        report = row['caps'][str(n)]
        check(report['gold']==goal and specs['reference']==row['specs']['reference'],'reference')
        for tag,spec in specs.items():
            out = r.output(spec,paid[:n],held,labels[:n])
            check(out==report['outputs'][tag],f'output {tag} at {n}')
            errors = np.abs(np.asarray(out[3])-goal)
            check(report['score'][tag]==int((errors<=20).sum()) and
                  report['mae'][tag]==errors.mean(),'endpoint')
        check(report['score']['reference']==128,'feasibility')
    check(set(row['specs'])==set(specs)|{'binary','binary32'},'coverage')


def checks(rows,public=False):
    keys = list(product(t.GROUPS,t.KINDS,range(2),range(2)))
    check([(q['group'],q['kind'],q['twin'],q['early']) for q in rows]==keys,'membership')
    for i,q in enumerate(rows):
        if not i%8:
            net = model(q['group'],public)
        inspect(q,net)
    for i in range(0,len(rows),4):
        a,b,c,d = rows[i:i+4]
        check(a['paid'][:16]==c['paid'][:16],'twins')
        for key in BASE:
            check(a['caps']['16']['outputs'][key]==c['caps']['16']['outputs'][key],'hidden use')
        for x,y in ((a,b),(c,d)):
            check(sorted(x['paid'])==sorted(y['paid']),'matched orders')
    return {f'{k}_{early}':summary([q for q in rows if q['kind']==k and q['early']==early])
            for k,early in product(t.KINDS,range(2))}


def summary(rows):
    total = dict(tests=32*len(rows),units=sum(q['charge'] for q in rows))
    for n in ('16','32'):
        arms = BASE if n=='16' else (*BASE,*[name+'32' for name in (*BASE,*AUX)])
        total[n] = {key:sum(q['caps'][n]['score'][key] for q in rows) for key in arms}
    out = [q['caps']['32']['outputs'] for q in rows]
    total['hash_changed'] = {key:sum(v['conditional32'][0]!=v[key][0] for v in out)
                             for key in ('conditional','replay32','neutral32','suppress32','mutate32')}
    total['mutation_changes_outputs'] = sum(v['conditional32'][3]!=v['mutate32'][3] for v in out)
    return total


def archive():
    return lzma.decompress(base64.b64decode(Path('rheology/late.xz.b64').read_bytes()))


if __name__=='__main__':
    raw = archive()
    result = checks(list(map(json.loads,raw.splitlines())),'--public' in sys.argv)
    print(json.dumps(dict(sha=sha256(raw).hexdigest(),summary=result),sort_keys=True))
