"""After selection only. Stratify outcomes by whether the two delivered rows were true."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import sys
if __package__:
    from .receive_read import w,check
else:
    from receive_read import w,check


def match(k,wire,wiring):
    check(len(wire)==6,'binding wire')
    def equivalent(a,b):
        if k=='Lag':
            return a[0]==b[0] and sorted(a[1:])==sorted(b[1:])
        return sorted(a)==sorted(b)
    return sum(equivalent(wire[3*j:3*j+3],wiring[j]) for j in (0,1))


def run(root):
    counts=defaultdict(Counter)
    for unit in w.archive(root,'reuse'):
        g,k=unit['g'],unit['k']
        if k in w.KINDS[:2]:continue
        _,rows=w.world(g,k)[0]
        zero=unit['arms']['absent']['score']['q']
        for m in ('intact','wrong','misleading'):
            v=unit['arms'][m]
            right=match(k,bytes.fromhex(v['message']),rows)
            entry=counts[f'{m}/{k}/{right}']
            delta=round((v['score']['q']-zero)*3072)
            entry['cases']+=1
            entry['change_bits']+=delta
            entry['improved']+=int(delta>0)
            entry['harmed']+=int(delta<0)
    return counts


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]) if len(sys.argv)>1 else Path('quorum')),sort_keys=True,separators=(',',':')))
