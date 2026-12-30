"""Length identifiability audit of failed integration. No changes to its budget."""
from recovery import *
from obligations import shortest
from unit_repair import oracle
from itertools import combinations,product
from pathlib import Path

def diagnose():
    record=json.loads(Path('live.txt').read_text().strip())
    assert record['status']=='ambiguous'
    words=[[4,4],[6,2],[1,7],[8,5]]
    tape=[(w,oracle(w)) for w in words]
    i=len(record['rejected'])
    branch=Repair(record['beam'][i],tape,record['fit'][i][4])
    options=branch.complete()
    probes=[shortest(p,q) for p,q in combinations(options,2)]
    print(json.dumps(dict(alternatives=len(options),pair_witnesses=probes)))
    small=[list(w) for w in product(range(9),repeat=2)]
    def grades():
        vm=[Program.load(compile_vm(g,branch.sign)) for g in options]
        return [[v.run(w) for w in small] for v in vm]
    table=grades()
    print(json.dumps(dict(distinct_through_two=len({str(row) for row in table}),
                exact_through_two=sum(row==[oracle(w) for w in small] for row in table))))
    # Diagnostic only. The missed query remains unaffordable under the original cap.
    for k in range(4):
        try:
            ask=branch.ask()
            if ask is None:
                print(json.dumps(dict(artifact=branch.export())))
                return
            w,p=ask
            if len(w)>4:
                print(json.dumps(dict(unresolved=len(w))))
                return
            reply=oracle(w)
            print(json.dumps(dict(word=w,predictions=p,reply=reply)))
            branch.observe(w,reply)
        except (ValueError,Limit) as exc:
            print(json.dumps(dict(reject=str(exc))))
            return
if __name__=='__main__':
    diagnose()
