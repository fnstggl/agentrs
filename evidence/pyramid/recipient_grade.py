"""The judge sees the deployed D01 bytes and physical recordings."""
import numpy as np
from lab.averaging import execute
from .records import digest,canonical,measure,require,eligible
from .grade import scores


def assess(t,goal,f):
    require(t['sha']==f['sha']==digest(canonical([t['x'],t['y']])) and
            t['binding']==goal['binding'] and (goal['g'],goal['k'])==(t['g'],t['k']),'recipient')
    cache,arms = {},{}
    def apply(raw):
        return execute(raw,t['x']),execute(raw,goal['x'])
    truth = np.asarray(goal['y'])
    for m,a in f['arms'].items():
        h = a['sha']
        require(digest(a['raw'].encode())==h,'program')
        if h not in cache:
            cache[h] = measure(apply,a['raw'])
        (train,z),_ = cache[h]
        orientation = 7-train if t['y'][0][0] else train
        require(a['wrong']==int(np.count_nonzero(orientation!=t['y'])),'remap')
        grade,fee = measure(scores,train,z,t['y'],truth,eligible(a['cost']) and eligible(t['cost'],10))
        arms[m] = dict(grade,cost=fee,artifact=h)
    for n in ('16','32'):
        for v in ('prediction','artifact','head'):
            require(arms[n+'-restore'][v]==arms[n+'-intact'][v] and
                    arms['none'][v]==arms['deleted'][v],'restored')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,execution={h:f for h,(_,f) in cache.items()})
