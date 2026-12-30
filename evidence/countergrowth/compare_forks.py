import json
import numpy as np
from collections import Counter
from recount import decode,refit,source,load_sample_images

images=load_sample_images().images
records=[json.loads(s) for s in open('study.jsonl')][3:]
both={(i,j):p for i,j,p in map(json.loads,open('forks.jsonl'))}
assert len(both)==32 and len(records)==192
counter=Counter()
for r in records:
    if r['policy']!='active' or r['law']!='hard':continue
    x,y=source(images[r['site']],r['seed'],r['law'])
    pair=decode(r['groups'],x)
    plans=both[r['site'],r['seed']]
    assert len(plans)==8
    for i,(true_pair,log) in enumerate(zip(plans,r['path']),8):
        j,a,p,guess,adv,bv,pred,ba,ans,after=log
        assert true_pair[ans]==after
        def output(k):return refit(pair,k,y,r['tape'][:i+1])[72:]
        actual=output(after)
        forced=output(true_pair[1-ans])
        guessed=output(guess[ans])
        counter['steps']+=1
        counter['both_correct']+=int(true_pair==guess)
        counter['false_alarm']+=int(true_pair[0]==true_pair[1] and guess[0]!=guess[1])
        counter['missed']+=int(true_pair[0]!=true_pair[1] and guess[0]==guess[1])
        counter['changed_graph']+=int(true_pair[0]!=true_pair[1])
        counter['changed_output']+=int(np.any(actual!=forced))
        counter['actual']+=int(np.sum(actual==y[72:]))
        counter['opposite']+=int(np.sum(forced==y[72:]))
        counter['forecast']+=int(np.sum(guessed==y[72:]))
        if i==15:
            counter['final_actual']+=int(np.sum(actual==y[72:]))
            counter['final_opposite']+=int(np.sum(forced==y[72:]))
            counter['final_change']+=int(np.any(actual!=forced))
print(dict(counter))
