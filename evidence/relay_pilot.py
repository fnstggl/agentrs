from lab.worlds.relay import *
from lab.relay import *
from time import process_time
import json,sys
k=int(sys.argv[1])
b=Bank(learn(past(k)))
for kind in ('fork','bridge','alien','keep','relabel'):
 for i in range(6):
    t=device(k,i,kind)
    def ask(w):return observe(t,w)
    w=schedule(k,i)
    d=[(u,ask(u)) for u in w[:8]]
    def grade(g,d):
        y=fit(g,d)
        q=table(g) if y==[0,1] else SPACE^table(g) if y==[1,0] else SPACE*y[0]
        return 1-(q^t).bit_count()/256
    tm=process_time()
    g,e,work,first=episode(b,d,ask,2000+i)
    a=process_time()-tm
    d+=[(r['word'],ask(r['word'])) for r in e]
    d+=[(u,ask(u)) for u in w[8:8+16-len(d)]]
    tm=process_time()
    h,_=cold(b,d)
    c=process_time()-tm
    print(json.dumps(dict(k=k,i=i,kind=kind,start=grade(first,d[:8]),live=grade(g,d),cold=grade(h,d),cut=grade(disconnect(g),d),n=len(e),a=a,c=c,work=work)),flush=True)
