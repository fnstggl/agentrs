"""Development evidence only. Novel equality patterns are the main unit of scoring."""
import json
import sys
from pathlib import Path
from itertools import product
import numpy as np
from . import traffic, read_tags, tags
from .verify import require, parse, _votes
from .tagtransfer import run as repeat_transfer

D=Path(__file__).parent/'streams'
seeds=range(50,66)
def read(name):
    return [parse(s) for s in (D/(name+'.jsonl')).read_text().splitlines()]

def avg(m,den,arms):
    return {a:round(sum(r['scores'][a][0] for r in m)*100/len(m)/den,2) for a in arms}
def basic(r):
    return {k:v for k,v in r.items() if k!='cpu'}

def receiver(index,file,buy,arm,rerun):
    a=read('reuse'+str(index))
    if rerun:
        # Each original recipient cohort began in a clean process.
        from . import pool
        for fn in (pool._prior,pool._tables,pool._subsets,pool._public): fn.cache_clear()
        repeats=list(repeat_transfer(str(D/(file+'.jsonl')),buy,arm))
        for x,y in zip(a,repeats,strict=True):
            require(basic(x)==json.loads(json.dumps(basic(y))),'recipient execution')
    expected=set(product(seeds,traffic.GROUPS['structural'],(arm,arm+'_32')))
    for r in a:
        key=r['seed'],r['kind'],r['key']
        require(key in expected and r['buy']==buy,'receiver')
        expected.remove(key)
        raw,Y,_=traffic.episode(r['kind'],r['seed'],recipient=True)
        v=tags.View(raw)
        p=r['ids']
        require(len(p)==8 and len(set(v.rev[p]))==8 and r['units']==64,'budget')
        require(r['y']==Y[p].tolist(),'answers')
        keep=np.ones(len(v.rep),bool)
        keep[v.rev[p]]=False
        raw_mask=np.ones(len(Y),bool)
        raw_mask[p]=False
        for a1,t in r['trees'].items():
            good=_votes(t,v.all,p,Y[p])==Y
            require(r['scores'][a1]==[int(good[v.rep][keep].sum()),int(good[raw_mask].sum())],'recipient predictions')
        require(r['trees']['intact']==r['trees']['restored'],'restoration')
    require(not expected,'missing recipients')
    for k,age in product(traffic.GROUPS['structural'],[arm,arm+'_32']):
        batch=[r for r in a if r['kind']==k and r['key']==age]
        print('receiver',k,age,avg(batch,179,['intact','erased','wrong','misleading','conservative']))
    return [(r['ids'],r['y']) for r in a]

def effect(rows):
    policies=('measured','flat','scrambled')
    expected=set(product(seeds,traffic.KINDS,policies))
    original={(r['seed'],r['kind']):r for r in read('v2')}
    indexed={}
    raw=traffic.episode('unchanged',0)[0]
    v=tags.View(raw)
    for r in rows:
        key=r['seed'],r['kind'],r['buy']
        require(key in expected,'ablation grid')
        expected.remove(key)
        _,Y,first=traffic.episode(r['kind'],r['seed'])
        p=r['ids']
        require(len(p)==32 and len(set(v.rev[p]))==31 and p[:8]==first and r['units']==256,'ablation cost')
        require(r['y']==Y[p].tolist(),'ablation receipt')
        if key[-1]=='measured':
            old=original[key[:2]]
            require(p==old['ids'] and r['log']==old['log'] and r['trees']['measured']==old['trees']['weave'],'repeat')
        indexed[key]=r
    require(not expected,'missing ablation')
    for k in traffic.GROUPS['structural']:
        out={}
        for s in seeds:
            _,Y,_=traffic.episode(k,s)
            x=[indexed[s,k,pol] for pol in policies]
            common=np.ones(len(v.rep),bool)
            for r in x:common[v.rev[r['ids']]]=False
            for r in x:
                p=r['ids'][:16]
                for a in policies+('pool',):
                    good=_votes(r['trees'][a],v.all,p,Y[p])==Y
                    out.setdefault((r['buy'],a),[]).append(good[v.rep][common].mean())
        for b in policies:
            print('common holdout at 16',k,'buyer',b,{a:round(float(np.mean(out[b,a]))*100,2)
                 for a in policies+('pool',)})
def main():
    q=read('v2')
    c=read('cross')
    print(read_tags.audit(q,seeds,['contrast']))
    print(read_tags.audit(c,seeds,['learned','fixed']))
    for r,o in zip(c,read('development'),strict=True):
        for field in ['ids','y','log','diagnosis','buy','seed','kind']:
            require(r[field]==o[field],'changed history')
        for key in o['trees']:
            require(r['trees'][key]==o['trees'][key],'changed tree')
    for k in traffic.KINDS:
        m=[r for r in q if r['kind']==k]
        for arm in ['single','live','pool','weave','flat','scramble','weave_32','pool_32']:
            values=[r['scores'][arm] for r in m]
            rates=[round(sum(a[i][0] for a in values)*100/(16*156),2) for i in ([1] if arm.endswith('_32') else [0,1])]
            print(k,arm,rates,'perfect feature',sum(a[-1][3]==0 for a in values))
    repeat='--repeat' in sys.argv
    require(receiver(1,'development','learned','live',repeat)==receiver(2,'v2','contrast','weave',repeat),
            'shared acquisition')
    effect(read('ablate'))
    print('Development only. D09 hold.')
if __name__=='__main__': main()
