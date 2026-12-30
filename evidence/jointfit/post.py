from extend import learn,pad
from run import score
import json,copy

def check(r):
    data=[(w,y) for w,y,_ in r['tape']]
    models={}
    rules={}
    for n in [8,16,32]:
        g,rule,reject=learn(data[:n])
        assert learn(data[:n][::-1])[0]==g
        models[str(n)]=g
        rules[str(n)]=[rule,reject]
    models['pad']=pad(r['locks']['live'])
    obs=r['locks']['live']['table']
    g=models['16']
    # Find the first new edge returning a token toward the display.
    axis=rules['16'][0]['axis']
    opts=[(abs(axis[d]),a,d,s) for a,row in enumerate(g['table']) for d,s in enumerate(row)
          if s>=0 and abs(axis[d])<abs(axis[s]) and (d>=len(obs[a]) or obs[a][d]!=s)]
    edge=None
    if opts:
        _,a,d,s=min(opts)
        edge=[a,d,s]
        cut=copy.deepcopy(g)
        cut['table'][a][d]=-1
        models['cut']=cut
        restore=copy.deepcopy(cut)
        restore['table'][a][d]=s
        assert restore==g
        models['restore']=restore
    output={}
    for name,graph in models.items():
        for n in ([32] if name=='32' else [16,32]):
            output[name+'_'+str(n)]=score(r,graph,n)
    return dict(models=models,rules=rules,edge=edge,output=output)
if __name__=='__main__':
    for line in open('tapes.jsonl'):
        print(json.dumps(check(json.loads(line)),separators=(',',':')),flush=True)
