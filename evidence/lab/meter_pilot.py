import sys,json
from time import process_time_ns
from .meter import align,live,reader,RAW,SUB,predict,_fit
from .worlds.format_meter import instrument,words,setup,questions,channel
from .stream_batch import solve
from .meter import BASE

def practice(h,k,N=12):
    t=process_time_ns()
    episodes=[]
    for i in range(N):
        s=63000000+h*100+i
        f=instrument(h,s,k)
        episodes.append([(w,f(w)) for w in words(f'past/{s}',16,12)])
    tab,m=align(episodes)
    return tab,dict(m,table=tab,practice=N,cpu_ns=process_time_ns()-t)

def test(g,d,labels):
    fitted=g,_fit(g,d)
    hits=sum(predict(fitted,w)[-1]==y for w,y in labels)
    return hits/len(labels)

if __name__=='__main__':
    for h in (710,711):
        p,info=practice(h,'practice')
        for k in ['csv','lines','runs','keep','relabel']:
            seed=65000000+h
            f=instrument(h,seed,k)
            a=live([(w,f(w)) for w in setup(seed)],f,p,seed)
            d=a['data']
            graphs={'live':a['graph']}
            bills={}
            for name,q in [('cold',p),('raw',RAW),('modular',SUB)]:
                graphs[name],bills[name]=reader(d,q,'restart',1800,144)
            graphs['merge'],bills['merge']=solve(dict(graph=BASE,labels=list(range(4))),d,seed)
            labels=[(w,f(w)[-1]) for w in questions(seed)[:256]]
            scores={n:test(g,d,labels) for n,g in graphs.items()}
            print(json.dumps(dict(history=h,seed=seed,kind=k,info=info,live=a,graphs=graphs,bills=bills,scores=scores),separators=(',',':')),flush=True)
