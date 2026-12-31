"""Reopen grades, with one common rate-fit tape plus the arm's own local calibration."""
from .collect import read,archive,measure
from .judge import evaluate,check
from . import host
from lab.allot_rule import emit
from lab.allot import build
from work.route import require,canonical,digest


def grade(g,k,record,tape,neutral,twin):
    s = host.site(g,k)
    w = host.goals(g)
    target = [host.clean(s,a) for a in w]
    x,y = tape['data']['x'],tape['data']['y']
    prefix = x[:16],y[:16]
    choices = dict(early=prefix,frozen=prefix,neutral=(neutral['data']['x'],neutral['data']['y']),
                   suppress=(x[:24],y[:24]),repeat=(x[:16]*2,y[:16]*2),
                   exchange=(x,y[:24]+twin['data']['y'][24:]))
    results = {}
    branches = record['branches']
    for name,q in dict(**branches,frozen=branches['early']).items():
        own = choices.get(name,(x,y))
        require(q['evidence']==digest(canonical(own)),'training history')
        m = q['model']
        raw = (emit(m['rule'],m['v'],m['edit']) if m['kind']=='induced'
               else build(m['kind'],m['v'])).dump()
        require(digest(raw.encode())==m['sha'],'executable')
        if name not in ('frozen','early','long','fresh'):
            require(q['parent']==record['sha'],'snapshot')
        charges = [record['loading'],q['cost']]
        if name not in ('frozen','early','long','fresh'):
            charges.append(branches['early']['cost'])
        ok = (all(check(t,30) for t in charges) and sum(t['cpu'] for t in charges)<=30
              and check(tape['cost'],30) and (name!='neutral' or check(neutral['cost'],30)))
        data = {}
        for key,(u,r) in [('common',prefix if name=='early' else (x,y)),('own',own)]:
            grade = evaluate(raw,u,r,w,target)
            data[key] = dict(**grade,credit=grade['hits'] if ok else 0)
        results[name] = dict(**data,eligible=ok)
    require(results['restore']==results['advance'],'restored scores')
    split = next((i+1 for i,(a,b) in enumerate(zip(y,twin['data']['y'])) if a!=b),None)
    return dict(split=split,scores=results)


def run():
    r,t,n = read('revision','late'),read('tapes','late'),read('tapes','neutral')
    def unit(g,k):
        twin = t[g,{'Queue':'Flexible','Flexible':'Queue'}.get(k,k)]
        result,c = measure(grade,g,k,r[g,k],t[g,k],n[g,k],twin)
        return dict(g=g,k=k,cost=c,**result)
    archive('grade-revision','late',unit)


if __name__=='__main__':
    run()
