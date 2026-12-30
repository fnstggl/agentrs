import json,sys
from interface import read,queries,label
from copygraph import compile_copy,refit
from lab.graph import Program
from time import process_time_ns

def score(r,g,n):
    k,p=r['source'],r['binding']
    if len(g['table'][0])>32:return {'failed':'cell bound','cells':len(g['table'][0])}
    try: raw=compile_copy(g,list(range(25)))
    except ValueError:return {'failed':'D01 limit'}
    code=refit(g,r['tape'][:n])
    obj=Program.load(code.dump())
    got=[]
    first=None
    for w,tags in queries(p):
        truth=read(k,p,w,tags)
        x=[a*25+t for a,t in zip(w,tags,strict=True)]
        out=raw.run(x)
        color=obj.run(x)
        if out!=truth and first is None:
            j=next(j for j in range(len(w)) if out[j]!=truth[j])
            first=[w[:j+1],tags[:j+1],truth[:j+1],out[:j+1]]
        got.append([int(out==truth),int(color==list(map(label,truth))),sum(x==y for x,y in zip(out,truth)),len(w)])
    fit=sum(raw.run([a*25+i+1 for i,a in enumerate(w)])==y for w,y,_ in r['tape'][:n])
    return dict(scores=got,totals=list(map(sum,zip(*got))),fit=fit,first=first,program=json.loads(obj.dump()))
if __name__=='__main__':
    for line in open(sys.argv[1]):
        r=json.loads(line)
        start=process_time_ns()
        results={name+str(n):score(r,g,n) for name,g in r['locks'].items()
                 for n in ([32] if name=='all32' else [16,32])}
        print(json.dumps(dict(results=results,ns=process_time_ns()-start),separators=(',',':')),flush=True)
