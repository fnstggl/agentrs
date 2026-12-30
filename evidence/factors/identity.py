"""Falsify all independent compositions of the supplied transformations."""
import itertools,json,sys
from directed_check import controller,check


def obstruction(r):
    init,step,answer=controller(r['id'])
    families=[s.split('/') for s in r['bank']]
    # Restrict witness to a subalphabet. Consider ALL injective assignments
    # to that subalphabet (every one extends to a permutation).
    for count in [1,2,3]:
        mappings=[m for g in families for m in itertools.permutations(g,count)]
        q0=bytes(len(mappings))
        for chosen in itertools.combinations(range(6),count):
            known={}
            queue=[(q0,init,'')]
            known[q0]=(init,'')
            for q,t,w in queue:
                if len(w)>=8:
                    break
                for j,x in enumerate(chosen):
                    nxt=step(t,x)
                    key=bytes(int(m[j][v]) for m,v in zip(mappings,q))
                    p=w+str(x)
                    if key in known:
                        prev,left=known[key]
                        if left and prev[1]!=nxt[1]:
                            check(answer(left)[-1]!=answer(p)[-1])
                            return [left,p,answer(left)[-1],answer(p)[-1]]
                    else:
                        known[key]=(nxt,p)
                    # Keep prefixes even when their responses happened to agree.
                    queue.append((key,nxt,p))
    return None


if __name__=='__main__':
    for r in map(json.loads,open(sys.argv[1])):
        print(json.dumps([r['id'],obstruction(r)]))
