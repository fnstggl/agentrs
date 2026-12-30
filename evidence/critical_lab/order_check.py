from order import *
from certify import orientation,candidates
from project import inputs,project
import json
def main():
    tested=miss=0
    for r in map(json.loads,open('results.jsonl')):
        if r['kind'] not in ('relay','fork'):continue
        b=Belief(r['first']+[[x,y] for x,y,p in r['control']['learn']['actions']])
        d=Resolve(b)
        pool=candidates(b)
        legal=set(int(g) for g in pool if orientation(int(g)) is not None)
        for g in pool[:100]:
            rc,h=d.one(int(g),int(g),3,1500000)
            assert rc>=0 and bool(rc)==(g in legal) and (h is None or h==g)
            tested+=1
        for v in BIT[b.free]:
            for lo,hi in [(int(v),ALL),(0,ALL^int(v))]:
                rc,h=d.one(lo,hi,7,1500000)
                if rc<0:miss+=1;continue
                valid=[g for g in legal if (g&lo)==lo and (g&~hi)==0]
                assert bool(valid)==bool(rc) and (not rc or h in valid)
                tested+=1
    print('matched',tested,'censored',miss)
if __name__=='__main__':main()
