"""Post-selection control. Exercise the independent identifier on the real interface."""
from time import process_time
import json
from lab.graph import check,Program
from work.route import canonical,digest
from .experiment import build,fit,run_bit,pilot_inputs,fresh
from .report import read,GROUPS
from .host import answer
from .interrogate import identify


def trial(r):
    spec=r['spec']
    h=r['group']
    public=pilot_inputs(h)
    paid=r['paths']['passive']['paid'][:8]
    receipts=[]
    def request(x):
        check(len(x)==12 and len(receipts)<8)
        receipt=digest(canonical([paid,x]))
        y=answer(spec,x)
        receipts.append(dict(prefix=receipt,x=x,y=y))
        paid.append([x,y])
        return y
    found=identify(request)
    n=len(receipts)
    check(n<=6)
    # Fill every remaining request including those on the simpler controls.
    while len(receipts)<8:
        request(public['offered'][len(receipts)][0])
    vm=Program.load(build(found).dump())
    code=digest(vm.dump().encode())
    scores={}
    for cap in (16,32):
        if cap==32:
            paid.extend([[x,answer(spec,x)] for x in public['late']])
        check(len(paid)==cap)
        cold,bank=fresh(paid,public['design'])
        labels,votes=fit(vm,paid)
        # Reuse a score only on equality of program bytes, new head and
        # exactly the same held questions as the earlier deployment.
        ref=r['paths']['passive']['results'][str(cap)]['reference']
        check(list(found)==spec and code==ref['hash'] and labels==ref['head'])
        check(ref['histories']==128)
        check(all([labels[q] for q in run_bit(vm,x)]==y for x,y in paid))
        scores[str(cap)]=dict(hash=code,head=labels,votes=votes,score=ref['terminal'],
              pooled=cold['best'],survivors=len(bank),commands=sum(len(x)*16 for x,y in paid),
              same=(list(cold['best'])==spec or (spec[0]=='invert' and cold['best']==('keep',))))
    return dict(group=h,kind=r['kind'],side=r['side'],calls=n,recovered=found,
               evidence=digest(canonical(paid)),queried=digest(canonical(receipts)),scores=scores)


def audit():
    return [trial(r) for h in GROUPS for r in read(h)]


if __name__=='__main__':
    print(json.dumps(audit(),sort_keys=True,separators=(',',':')))
