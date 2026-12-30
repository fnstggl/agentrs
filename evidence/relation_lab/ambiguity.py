"""Classify mistakes on already graded cases. No additional purchases or fits."""
from compare import Prior,Search,check,eval_many,catalog,pairs,family,test,freeze
from bundle import unpack
from collections import Counter
import json
import numpy as np

def run():
    prior=Prior()
    gs,_=catalog(prior)
    indices={g:i for i,g in enumerate(gs)}
    total=Counter()
    for line in unpack('finaldata').splitlines():
        r=json.loads(line)
        if len(r['pair'])<2:continue
        k,seed=r['task'],r['seed']
        for item in r['pair']:
            f=family(k,seed)[item['side']]
            live=item['arms']['live']
            w=[tuple(x) for x in live['x']]
            y=live['y']
            q,z,_=test(f,seed+36000)
            a,b,_=pairs(f,seed+41000)
            d=eval_many(gs,w+q+a)
            counts=(d[:,:16]!=np.array(y[:16])).sum(1)
            fits=(counts==0)|(counts==16)
            errors=(d!=np.array(y+z+b))^(counts==16)[:,None]
            ok=fits&~errors.any(1)
            check(ok.any())
            s=Search(prior)
            s.add(w[:8],y[:8])
            s.grow(16)
            s.grow(8)
            for j in range(8,16):
                s.add([w[j]],[y[j]])
                s.grow(8)
            local=[indices[g] for g in s.bank]
            win=indices[freeze(live['log'][-1]['g'])]
            check(fits[win] and win in local)
            exact=fits[local].sum()
            # Strict. Require a rival to get ALL future responses including
            # 17..32, the balanced test AND opposite-answer pairs right.
            missing=not ok[local].any()
            right=ok[win]
            observed=(~errors[win,32:]).all()
            bad=errors[win,32:160].sum()
            check(128-bad==item['scores']['live16'][0])
            # Give the frozen graph even an oracle two-bin head.
            best=0
            for t in (0,1):
                targets=np.asarray(z)[d[win,32:160]==t]
                best+=min(sum(map(int,targets)),len(targets)-sum(map(int,targets)))
            check(best<=bad)
            gap=errors[win,16:32].sum()
            flags=dict(missing=int(missing),chosen=int(right),overlooked=int(not missing and not right),
                  fullyCorrectHeld=int(observed),uniqueWrong=int(exact==1 and not observed),
                  refutedByLate=int(gap>0),refutedAndWrong=int(gap>0 and not observed),
                  mistakes=int(bad),unfixable=int(best),mistakesMissing=int(missing)*int(bad))
            print(seed,k,item['side'],int(exact),int(fits.sum()),dict(flags))
            total.update(flags)
    print(dict(total))
if __name__=='__main__':run()
