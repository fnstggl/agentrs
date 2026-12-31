"""Re-execute adaptive and fixed actions in order and rebuild from the paid tape."""
import sys
from .acquire import sequence
from .solve import solve_case
from .records import FIRST,archive,read,digest,canonical,require,measure


def decisions(b,t):
    index = 0
    def answer(w):
        nonlocal index
        require(w==t['x'][index],f'first divergent purchase {index+1}')
        index += 1
        return t['y'][index-1].copy()
    result = sequence(b,answer,t['g']-FIRST)
    for name in result:
        require(canonical(result[name])==canonical(t[name]),'mismatch '+name)
    require(index==32,'incomplete')
    return digest(canonical(result))


def exact(u):
    if type(u) is dict:
        return {k:exact(v) for k,v in u.items() if k not in ('fit','cost','emission','repair','parent_cost')}
    return u


def audit(b,t,fit,stage='fit',acquisition=True,parent=None):
    result = dict(g=t['g'],k=t['k'],sha=t['sha'],actions=0)
    if acquisition:
        result['buy'],result['buyer_cost'] = measure(decisions,b,t)
    if stage=='joint':
        from .exchange import unit
        second,cost = measure(unit,t,parent,stage)
    elif stage=='real':
        from .propose import unit
        second,cost = measure(unit,t,stage)
    else:
        second,cost = measure(solve_case,stage,t)
    require(canonical(exact(second))==canonical(exact(fit)),'decision path')
    result['cost'] = cost
    result['fit_sha'] = digest(canonical(exact(second)))
    result['arms'] = {k:dict(cost=m['cost'],artifact=digest(m['raw'].encode()))
                      for k,m in second['arms'].items()}
    return result


if __name__=='__main__':
    b = sys.argv[1]
    stage = sys.argv[2] if len(sys.argv)>2 else 'fit'
    a,f = read('tapes-'+b),read(stage+'-'+b)
    source = read('real-'+b) if stage=='joint' else {}
    archive('replay-'+stage+'-'+b,lambda g,k:audit(b,a[g,k],f[g,k],stage,stage=='fit',source.get((g,k))))
