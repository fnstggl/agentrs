"""Exhaustively enumerate all ternary maps over the four forecast signs."""
import json
import itertools
from collections import Counter

def dominant(v):
    c=Counter(v)
    return max(range(3),key=lambda x:c[x])

def test():
    stored=json.load(open('pack.txt'))
    # The codec rounds squared distances to nearest sixteenth.
    f=[[int(((j-b)**2+8)//16<((j-a)**2+8)//16) for j in range(31)]
       for a,b in ((1,7),(4,14),(12,22),(20,28))]
    for a,v,branches in stored['options']:
        score=0
        for y in (0,1):
            compatible=[row for row in f if (row[a[0]] if a else 0)==y]
            if not compatible:continue
            types=list(zip(*compatible))
            keys=list(dict.fromkeys(types))
            current=[0,30]*7+[1]+(a or [])
            future=current+[0,2,6,8,12,14,16,19,20,23,24,25,26,27,28,29]
            values=[]
            for output in itertools.product(range(3),repeat=len(keys)):
                slots=[output[keys.index(t)] for t in types]
                matches=0
                for truth in compatible:
                    for tape in (current,future):
                        head=[dominant(truth[i] for i in tape if slots[i]==s) for s in range(3)]
                        matches+=sum(head[s]==v0 for s,v0 in zip(slots,truth))
                values.append(matches)
            score+=max(values)
        assert score==round(v*248)
        print(a,score,'of 248')
if __name__=='__main__':test()
