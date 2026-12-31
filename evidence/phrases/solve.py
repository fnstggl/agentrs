"""Induce from one purchased prefix and commit a single D01 graph before judgment."""
import sys
import numpy as np
from lab.phrase_cost import build
from .constraints import aligned,verify
from .records import require,digest,canonical,measure,archive,read
from .port import model,history,prices
from .bank import STAGES


def emit(spec):
    spec = model(**spec)
    vm = build(**spec)
    raw = vm.dump()
    return dict(spec=spec,raw=raw,sha=digest(raw.encode()),cells=len(vm.initial),nodes=len(vm.ops),
        units=len(vm.ops)+sum(len(z[2]) for z in vm.ops if z[0]=='gather'))


def privileged(g,k):
    from .host import install
    mode,key,_ = install(g,k)
    if mode=='line':
        return model(mode)
    if mode=='key':
        return model(mode,glyph=key)
    return model(mode,[[int(j in key[i]) for j in range(1,25)] for i in range(1,25)])


def library(x,y):
    a,d = aligned(x,y)
    i,j = np.indices((24,24))
    sets = [np.ones_like(i),np.zeros_like(i),(i-j)%2==0,(i//12)==(j//12),(j-i)%24<12]
    options = [model('line')]+[model('key',glyph=v) for v in range(1,25)]
    paid = [int(np.count_nonzero(d!=4))]+[int(np.count_nonzero(4-(a==v)!=d)) for v in range(1,25)]
    for values in sets:
        mat = values.astype(int).tolist()
        for law in ('optimal','suffix'):
            options.append(model(law,mat))
            paid.append(verify(a,d,law,mat)[0])
    p = int(np.argmin(paid))
    return options[p],dict(paid=paid,pick=p)


def base(g,k):
    data = {}
    for m,spec in [('oracle',privileged(g,k)),('line',model('line'))]:
        v,c = measure(emit,spec)
        data[m] = dict(v,cost=c)
    return data


def unit(t,m):
    x,y = t['x'],t['y']
    history(x,y,32)
    require(t['prices']=={str(n):prices(n) for n in (16,32)} and
            t['sha']==digest(canonical([x,y])),'purchase commitment')
    arms,log={},{}
    if m=='base':
        arms = base(t['g'],t['k'])
    else:
        for n,tag in [(16,''),(32,'-cold')]:
            a,d = x[:n],y[:n]
            if m in STAGES:
                from .bank import solve
                (spec,first,info),cost = measure(solve,a,d,m)
                choices = [(m,spec),(m+'-first',first)]
            else:
                if m=='rival':
                    from .rival import solve
                else:
                    require(m=='library','mode')
                    solve = library
                (spec,info),cost = measure(solve,a,d)
                choices = [(m,spec)]
            log[str(n)] = dict(prefix=digest(canonical([a,d])),**info)
            for key,s in choices:
                v,e = measure(emit,s)
                bill = dict(cpu=cost['cpu']+e['cpu'],wall=cost['wall']+e['wall'],
                            kib=max(cost['kib'],e['kib']))
                arms[key+tag] = dict(v,cost=bill,fit=cost,emission=e)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,log=log)


def audit(t,old,m):
    v,cost = measure(unit,t,m)
    require(old['sha']==v['sha'] and canonical(old['log'])==canonical(v['log']),'path mismatch')
    require(v['arms'].keys()==old['arms'].keys(),'membership')
    for key,d in v['arms'].items():
        require(d['raw']==old['arms'][key]['raw'],'released bytes')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],actions=0,cost=cost,
                path=digest(canonical(v['log'])),released={k:d['sha'] for k,d in v['arms'].items()})


if __name__=='__main__':
    b = sys.argv[1]
    data = read('tapes-'+b)
    for s in sys.argv[2:]:
        if s.startswith('again-'):
            m = s[6:]
            old = read(m+'-'+b)
            archive(s+'-'+b,lambda g,k:audit(data[g,k],old[g,k],m))
        else:
            archive(s+'-'+b,lambda g,k:unit(data[g,k],s))
