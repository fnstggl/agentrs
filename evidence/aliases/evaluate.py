"""Fresh evaluator loading committed D01 programs. Never initialize a writer."""
import sys
from .acquire import ROOT,restart,read,measure
from .judge import grade,over,DEADLINES
from .host import source,goals,effects
from work.route import canonical,digest,require


def evaluate(row,t):
    g,k = row['g'],row['k']
    spec = source(g,k)
    words = goals(g)
    target = [effects(spec,w)[1] for w in words]
    out = {}
    for d,a,n in DEADLINES:
        part = row['caps'][str(a)]
        x,y = t['data']['x'][:n],t['data']['y'][:n]
        require(part['prefix']==digest(canonical([x[:a],y[:a]])),'history')
        fail = over(part['cost']) or over(t['cost'])
        for name,raw in part['raw'].items():
            r = grade(raw,x,y,words,target,fail)
            require(r['hash']==part['programs'][name],'changed')
            out.setdefault(name,{})[d] = r
        require(out['live'][d]==out['restore'][d],'restoration')
        for h in ('z','paid','hits','head'):
            require(out['live'][d][h]==out['sham'][d][h],'sham')
    for name,v in out.items():
        require(v['16']['hash']==v['frozen']['hash'] and v['16']['z']==v['frozen']['z'],'freeze')
    return out


def main(buyer):
    raw,tape = [{(r['g'],r['k']):r for r in read(stage,buyer)} for stage in ('emitted','tapes')]
    def unit(buyer,g,k):
        arms,cost = measure(evaluate,raw[g,k],tape[g,k])
        return dict(g=g,k=k,buyer=buyer,arms=arms,cost=cost)
    restart('written',buyer,unit)


if __name__=='__main__':
    main(sys.argv[1])
