from common import *
import collections
rows=load('stream-dev'); logs=[r for r in rows if 'log' in r]
D={(r['world'],r['stream'],r['origin'],r['arm']):r for r in rows if 'arm' in r}
# origins per stream order; kin gives operations not indices -> coverage by count per operation
cov=collections.Counter(); split=collections.Counter(); over=0
for l in logs:
    ops=collections.Counter(D[l['world'],l['stream'],g,'within']['operation'] for g in range(16)); assert set(ops.values())=={8}
    c=collections.Counter(o for k in l['kin'].values() for o in k)
    for o in ops:
        cov[o]+=min(c[o],8); over+=max(0,c[o]-8)
        split[sum(collections.Counter(k).most_common(1)[0][0]==o for k in l['kin'].values())]+=1
print('origins covered by some word per op of 128',cov,'counted twice at least',over,'words per operation',split)
# final kin purity vs chance if one word took all: 50%. Pair measure: same-op pairs that share a word
tp=fp=0; allp=0
for l in logs:
    for k in l['kin'].values():
        c=collections.Counter(k); n=len(k); tp+=sum(v*(v-1)//2 for v in c.values()); fp+=n*(n-1)//2-sum(v*(v-1)//2 for v in c.values())
    allp+=2*28
print('pairs same word & same op',tp,'wrong pairs',fp,'of possible same-op pairs',allp,'recall',tp/allp)
