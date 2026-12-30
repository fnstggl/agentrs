"""Replay learner and extra solver arms on exactly the same acquired evidence."""
import argparse,json,time,resource
from pathlib import Path
import numpy as np
from .experiment import terminal,fit_models,write,load_episode
from .discovery import Space,candidate,export
from .program import compile_graph
from . import freecold,induce,relations

def fits(X,ids,y,models,rel):
    s=Space(X)
    y=np.asarray(y)
    record={}
    for n,suffix in [(16,''),(32,'_32')]:
        ix=ids[:n]
        Y=y[:n]
        result=candidate(s,ix,Y,models[0])
        for name,model in [('equiv',rel[0]),('equiv_shuffle',rel[1]),('equiv_fixed',None)]:
            record[name+suffix]=relations.change(s,ix,Y,result,model)
        record['full'+suffix]=freecold.solve(X[ix],Y)
        record['faces'+suffix]=induce.solve(X[ix],Y)
        record['uniform'+suffix]=induce.solve(X[ix],Y,learned=False)
        if n==16: record['repeat']=export(s,result)
    return record

def main(src,dst):
    path=Path(dst)
    path.mkdir(exist_ok=False,parents=True)
    t=time.process_time()
    models,receipt=fit_models()
    rel=relations.train_relation()
    trained=time.process_time()-t
    expected=[]
    with (path/'units.jsonl').open('x') as f:
        for folder in src:
            for r in map(json.loads,open(Path(folder)/'units.jsonl')):
                if r['domain']!='event': continue
                k,seed,ids,y=r['kind'],r['seed'],r['ids'],r['y']
                X,truth,_=load_episode('event',k,seed)
                start=time.process_time()
                more=fits(X,ids,y,models,rel)
                r['extra_cpu']=time.process_time()-start
                for name,tree in more.items():
                    r['trees'][name]=tree
                    r['graphs'][name]=compile_graph(tree,10)
                    r['scores'][name]=[None if n==16 and name.endswith('_32') else
                        int(np.sum(truth==terminal(X,tree,ids[:n],y[:n]))) for n in (16,32)]
                if r['graphs']['repeat']!=r['graphs']['live']: raise ValueError('mismatched frozen graph')
                f.write(json.dumps(r,separators=(',',':'))+'\n')
                expected.append(['event',k,seed,r['policy']])
    write(path/'manifest.json',dict(arms=list(r['graphs']),expected=expected))
    write(path/'runtime.json',dict(prior=receipt,transform=rel[2],train_cpu=trained,
          elapsed_cpu=time.process_time()-t,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("inputs",nargs="+")
    args=p.parse_args()
    main(args.inputs,args.out)
