"""Search process. No access to the host through this protocol."""
import sys,time
from policy import *
from bundle import unpack

prior=json.loads(unpack('train'))
choice,policy=[np.array(prior[k]) for k in ('which','buy')]
def wire(o):
    print(json.dumps(o,separators=(',',':')),flush=True)
def answer():
    return json.loads(sys.stdin.readline())

class State:
    def __init__(self,trained=True,fixed=False):
        self.agents=[Editor(choice if trained else None,fixed) for i in range(2)]
        self.which=None
    def step(self,x,y,width=10,mode='guided'):
        options=[]
        for inv,e in enumerate(self.agents):
            e.observe(x,[b^inv for b in y])
            beam=e.build(width,depth=2,mode=mode)
            options.append((e,beam))
        self.which=int(options[1][1][2][0]>options[0][1][2][0])
        self.e,self.beam=options[self.which]
        return self
    def best(self):
        return self.beam[0][0]
    def summary(self):
        return dict(g=self.best(),inv=self.which,bill=dict(sum((e.bill for e in self.agents),Counter())))
    def ask(self,i,style):
        obj=proposal(self.e,self.beam,i,style,policy)
        obj['bits']=[a^self.which for a in obj['bits']]
        return obj

def cold(x,y,width=10,mode='guided',trained=True,fixed=False):
    t=time.process_time_ns()
    s=State(trained,fixed).step(x,y,width,mode)
    return dict(s.summary(),cpu=time.process_time_ns()-t)

def rivals(x,y):
    out={}
    for n in (16,32):
        w,b=x[:n],y[:n]
        out[n]=dict(cold=cold(w,b),reverse=cold(w[::-1],b[::-1]),
                    pooled=cold(w,b,30,'wide'),plain=cold(w,b,30,'wide',False),
                    fixed=cold(w,b,22,'wide',False,True),randomSearch=cold(w,b,26,'random'),
                    replay=cold(x[:8],y[:8],30,'wide'))
        # Search at intermediate checkpoints with a wider shortlist.
        s=State()
        for j in range(0,n,8):
            s.step(w[j:j+8],b[j:j+8],20)
        out[n]['sparse']=s.summary()
    return out

def episode(v):
    start=time.process_time_ns()
    mode,x,y,seed=v
    x=list(map(tuple,x))
    s=State().step(x,y)
    initial=s.summary()
    plan=State().step(x,y) if mode=='blind' else s
    log=[]
    for i in range(8):
        info=plan.ask(seed+i,mode)
        wire(['offer',info])
        result=answer()
        w=info['x']
        if plan!=s:plan.step([w],[info['bits'][0]])
        s.step([w],[result])
        x.append(w)
        y.append(result)
        log.append(s.summary())
    raw=compile_graph(s.best())
    wire(['lock',raw])
    near=time.process_time_ns()-start
    late,t=answer()
    late=list(map(tuple,late))
    t0=time.process_time_ns()
    s.step(late,t)
    result=dict(initial=initial,log=log,late=s.summary(),cpu16=near,cpuExtra=time.process_time_ns()-t0)
    if plan!=s:result.update(imagined=plan.summary())
    if mode=='live':
        t0=time.process_time_ns()
        result.update(controls=rivals(x+late,y+t),controlCPU=time.process_time_ns()-t0)
    wire(['end',result])

if __name__=='__main__':
    for line in sys.stdin:
        episode(json.loads(line))
