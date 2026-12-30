"""Causal diagnostics of the exposed event compiler. No new practice."""
import base64
import json
import lzma
import sys
from collections import Counter
from time import process_time
import numpy as np
import torch
from lab.graph import check
from work.route import canonical,commit_once,digest
from . import distill,learning,teach,register as reg
from .acquire import TMP,ROOT,GROUPS,BUYERS,sha

SAVED='91b27e53708980e00d865feb39ad16959196353f9a640d2e78417081e564d213'
BASE=('learned','cut','sham','restore','static','cluster','dense')
TEST=('refit','threshold','diagonal','factor','padded','doubled','permuted')


def banks():
    raw=(ROOT/'review/retained.xz.b64').read_bytes()
    check(digest(raw)==SAVED)
    return json.loads(lzma.decompress(base64.b64decode(raw.strip(),validate=True)))


def refit(address,base,lag):
    labels=np.asarray(address)[:192]
    values=np.tile(base,(8,1))
    for i in range(1,8):
        if (labels==i).any():
            values[i]-=lag[labels==i].mean(0)
    return reg.canonical(labels,values)


def compile_view(net,x,y,ids):
    with torch.no_grad():
        addr,val,_=net(torch.tensor(x[None],dtype=torch.float32),torch.tensor(y[None],dtype=torch.float32))
        labels=addr[0].argmax(-1).numpy()[ids]
        z=val[0].T.numpy().astype(float)[:,ids]
        z[0]=x[ids]
        return reg.canonical(labels,z)


def compare(x,y):
    a,m=reg.decode(x)
    b,n=reg.decode(y)
    diff=np.abs(m[a].astype(int)-n[b])
    return dict(changed=int(diff.any()),entries=int((diff!=0).sum()),ticks=int(diff.sum()),
            partition=int(np.any((a[:,None]==a)!=(b[:,None]==b))))


def variants(net,prior,rows,bank):
    plans={k:prior['plans'][k] for k in BASE}
    raw,_=distill.graph.normalize(rows)
    out={}
    if prior['info']['protected']:
        check(plans['learned']==distill.graph.OLD)
        plans.update(dict.fromkeys(TEST,plans['learned']))
    else:
        p,w,_=bank[sha(raw)]
        x,y=reg.features(p,w)
        check(digest(x.tobytes()+y.tobytes())==prior['info']['summary'])
        m=sum(s*t[2] for t,s in zip(p,w,strict=True))/sum(w)
        diag=y.diagonal()
        product=np.outer(diag,diag)/m if m>0 else np.zeros_like(y)
        np.fill_diagonal(product,diag)
        original=plans['learned']
        check(reg.learned(net,x,y)[0]==original)
        plans['refit']=refit(original['address'],x,y)
        plans['threshold']=refit((diag>.5).astype(int),x,y)
        plans['diagonal']=reg.learned(net,x,np.diag(diag))[0]
        plans['factor']=reg.learned(net,x,product)[0]
        i=np.arange(192)
        plans['padded']=compile_view(net,np.pad(x,(0,192)),np.pad(y,((0,192),(0,192))),i)
        plans['doubled']=compile_view(net,np.tile(x,2),np.tile(y,(2,2)),i)
        perm=np.random.default_rng(970241).permutation(192)
        plans['permuted']=compile_view(net,x[perm],y[perm][:,perm],perm.argsort())
        out.update(mass=m,density=float(x.mean()),support=len(p),
                   diff={k:compare(original,plans[k]) for k in TEST})
    hashes={k:digest(distill.code(v).dump().encode()) for k,v in plans.items()}
    check(all(hashes[k]==prior['hashes'][k] for k in BASE))
    return dict(plans=plans,paid=sha(rows),info=out,hashes=hashes)


def unit(net,archive,pilot,bank):
    start=distill.cpu()
    paths={}
    for b in BUYERS:
        paid=pilot['paths'][b]['paid']
        fits={}
        for n in ('16','32'):
            prior=archive['paths'][b]['fits'][n]
            fits[n]=variants(net,prior,paid[:int(n)],bank)
        paths[b]=dict(fits=fits,scores={})
    fit=distill.cpu()-start
    costs=distill.assess(paths,pilot)
    for b,d in paths.items():
        for n,v in d['scores'].items():
            check(all(v[k]==archive['paths'][b]['scores'][n][k] for k in BASE))
            if n=='32':
                check(all(v[k+'32']==archive['paths'][b]['scores'][n][k+'32'] for k in BASE))
    return dict(group=pilot['group'],kind=pilot['kind'],paths=paths,costs=costs,
                fit=fit,cpu=distill.cpu()-start)


def run(groups):
    teach.configure()
    bank=banks()
    for h in groups:
        check(h in GROUPS)
        nets,hashes=distill.parameters(h)
        original=learning.compiled(h)[1]
        for a,r in zip(original,learning.read(h),strict=True):
            check(a['weights']==hashes)
            p=TMP/f'isolate-{h}-{r["kind"]}.json'
            if not p.exists():
                commit_once(p,canonical(unit(nets['learned'],a,r,bank)))
            print(h,r['kind'],round(json.loads(p.read_bytes())['cpu'],2),flush=True)


def archive():
    for h in GROUPS:
        rows=[json.loads((TMP/f'isolate-{h}-{k}.json').read_bytes()) for k in distill.host.KINDS]
        commit_once(ROOT/f'ablate-{h}.xz.b64',base64.b64encode(lzma.compress(canonical(rows)))+b'\n')


def summary():
    data={}
    cost=Counter()
    for h in GROUPS:
        rows=json.loads(lzma.decompress(base64.b64decode((ROOT/f'ablate-{h}.xz.b64').read_bytes())))
        for r,a in zip(rows,learning.compiled(h)[1],strict=True):
            check((h,r['kind'])==(r['group'],a['kind']))
            cost.update(fit=r['fit'],cpu=r['cpu'])
            for c in r['costs'].values():
                cost.update({'judge_'+k:v for k,v in c.items()})
            for b,d in r['paths'].items():
                for n,s in [('16',''),('32','32')]:
                    z=data.setdefault('/'.join([r['kind'],b,n]),{})
                    f=d['fits'][n]
                    scores=d['scores'][n]
                    for k in BASE+TEST:
                        u=scores[k+s]
                        if k in BASE:
                            check(u==a['paths'][b]['scores'][n][k+s])
                        check(u['hash']==f['hashes'][k])
                        q=z.setdefault(k,Counter())
                        q.update(iid=u['iid'][0],smooth=u['smooth'][0],abs=u['iid'][1],
                             effect=int(u['pred']!=scores['learned'+s]['pred']),paths=1)
                        if k in TEST and f['info']:
                            q.update(compare(f['plans']['learned'],f['plans'][k]))
                    check(all(u==scores[k] for k,u in d['scores']['16'].items()))
    return dict(cost=cost,cells=data)


if __name__=='__main__':
    if sys.argv[1]=='archive':
        archive()
    elif sys.argv[1]=='summary':
        print(canonical(summary()).decode())
    else:
        run(map(int,sys.argv[1:]))
