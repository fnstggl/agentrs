"""A delayed branch and interventions on its proposal inputs. Heads see actual data."""
from .later import START
from .records import (read,archive,measure,digest,require,canonical,total)
from . import mix,reweight


def run(t,first,receipts,neutral):
    g,k=t['g'],t['k']
    x,y=t['x'],t['y']
    require(first['sha']==digest(canonical([x[:16],y[:16]])) and
            t['sha']==digest(canonical([x,y])),'delayed branch')
    arms={}
    def add(label,a,b,method='live'):
        val,c=measure(mix.solve,a,b,g-START,receipts,method)
        actual=t['sha'] if label.endswith('-cold') else first['sha']
        val['work']['input_sha']=val['prefix']
        val['prefix']=actual
        arms[label]=dict(val,cost=c)
        return val
    add('freeze',x[:16],y[:16])
    add('stop24-cold',x[:24],y[:24])
    one=add('open-cold',x,y)
    two=add('identity-cold',list(x),list(y))
    require(one==two,'fresh execution')
    if not neutral:
        add('paired-cold',x,y,'paired')
        add('replay-cold',x[:16]*2,y[:16]*2)
        add('mutate-cold',x,y[:24]+[[-v for v in w]for w in y[24:]])
    return dict(g=g,k=k,sha=t['sha'],arms=arms,
                sequential=total(*(arms[z]['cost']for z in ('freeze','stop24-cold','open-cold'))))


if __name__=='__main__':
    logs=reweight.reports()
    first=read('buy-onset',START)
    for name in ('late','neutral'):
        tapes=read('buy-'+name,START)
        archive('reopen-'+name,lambda g,k:run(tapes[g,k],first[g,k],logs[g-START],
                                              name=='neutral'),start=START)
