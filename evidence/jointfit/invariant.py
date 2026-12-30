"""Counterfactual unit checks. Use only practice commands, no new interfaces."""
import json
from palette import unpack,options,lock,cold,remap,abstract
from practice import environment
from copygraph import compile_copy
from lab.graph import Program

def exercise(seed):
    tape,ask,_=environment(seed)
    _,seen=unpack(tape)
    bank,offers=options(tape)
    out=[]
    for d in offers:
        w=d['w']
        if len(set(w))<2:continue
        normal=list(range(1,len(w)+1))
        raw,c=ask(w,normal)
        moved,r=ask(w,d['tags'])
        assert moved==remap(raw,d['tags'])
        before=tape+[(w,normal,(raw,c))]
        after=tape+[(w,d['tags'],(moved,r))]
        assert unpack(before)[0]==unpack(after)[0]
        a,b=lock(before),lock(after)
        assert a==b
        # Fresh head projected onto all slots for a unit test only.
        # Use one position carrying a chosen tag. Do not add these test
        # observations to training or use the answers to rank the actions.
        inputs=[(i,t) for i in range(3) for t in range(1,25)]
        held=[ask([i],[t])[1][0] for i,t in inputs]
        def grade(g,table):
            p=Program.load(cold(g,table).dump())
            return sum(p.run([25*i+t])[0]==y for (i,t),y in zip(inputs,held))
        valid=moved in d["forecasts"]
        if valid:assert set(d['protect'])<=set(moved)
        out.append([len(w),len(set(raw)-set(seen)),len(set(moved)-set(seen)),grade(a,before),grade(b,after),valid])
    return out

if __name__=='__main__':
    result=[exercise(seed) for seed in range(50,54)]
    print(json.dumps(result,separators=(',',':')))
