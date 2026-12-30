import sys,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from lab.graph import Program
from machine import *

def verify():
    bills=Counter()
    sizes=Counter()
    tests=0
    for i,rule in enumerate(designs(3)[0]):
        # One physical column with both bands. No true calibration hit ID
        # is supplied to the algorithm. Compute replies by indexing history.
        mask=[int(min(abs(t%12-i%12),abs(t%12-(i//12)%12))<2) for t in range(192)]
        def expected(word):
            hits=[0,0,0]+[(mask[v] if v!=192 else 0) for v in word]
            return sum(rule[hits[j-3]*4+hits[j-2]*2+hits[j-1]] for j in range(3,len(hits)) if hits[j])
        tape=[]
        def pay(word,forecast):
            require(len(word)==32 and word not in tape)
            tape.append(word)
            if forecast['stage']=='distinguish':
                x=forecast['alive'].index(i)
                require(expected(word)==forecast['forecasts'][x])
            return expected(word)
        m,hit=identify(pay)
        require(mask[hit])
        p=Program.load(graph(m,mask))
        miss=mask.index(0)
        for bits in itertools.product((0,1),repeat=5):
            w=[hit if j else miss for j in bits]
            require(p.run(w)[-1]==expected(w))
            tests+=1
        for hist in range(8):
            j=0
            for shift in [2,1,0]:j=m[j][hist>>shift&1]
            require(m[j][2]==rule[hist])
        sizes[len(m)]+=1
        bills[len(tape)]+=1
    print('test rules',sum(sizes.values()),'D01 short words',tests,'states',dict(sizes),'calls',dict(bills))
    print('designs',len(designs(3)[1]),'states of question tree',split.cache_info().currsize)
    pts,w=anchor(0,3)
    for a in range(12):
        for b in range(12):
            one=lambda t:min(abs(t-a),abs(t-b))<=1
            require(one(decode(pts,sum(one(t) for t in w))))
    print('all 144 center pairs have a certified hit')
if __name__=='__main__':verify()
