from lab.span_center import centered
"""Find the shortest suffix rule beyond the prior that aliases a constant.
Deduce exact observational indistinguishability, confirm via two live runs."""
from itertools import product
from lab.span_live import acquire
from lab.graph import Program
import json

def witness():
    raw,obs,b,a=acquire(lambda w:0,[],centered)
    for n in range(1,10):
        for pat in product((0,1),repeat=n):
            def ask(w):
                return int(w[-n:]==pat)
            if not any(ask(w) for w,_ in obs):
                assert acquire(ask,[],centered)==(raw,obs,b,a)
                assert Program.load(a).run(pat+(0,))[-1]==0 and ask(pat)==1
                return dict(suffix=''.join(map(str,pat)),states=n+1,
                            paid=[''.join(map(str,w)) for w,y in obs],
                            all_zero_replies=True,first_miss=pat)
if __name__=='__main__':print(json.dumps(witness()))
