"""Post-hoc support audit on existing measurements. No new programs or purchases."""
from measure import data,simulate,refit,Counter,np,json

def inspect(rows):
    practice=np.array([r[4] for r in map(json.loads,open('practice.jsonl'))])
    d=(practice[:,1:]-practice[:,:1])/896
    print('practice pairs, positive, zero, negative, mean, std',d.size,(d>0).sum(),(d==0).sum(),(d<0).sum(),d.mean(),d.std())
    for k in ('live','disagree','coverage','passive'):
        cnt=Counter()
        for r in rows:
            x=np.random.default_rng(r['seed']).integers(0,9,size=(96,14),dtype=np.int32)
            x[:8]=0
            path=r['policies'][k]['events']
            x[8:16]=np.vstack([e['word'] for e in path[:4]])
            z=simulate(r['teacher'],x)
            end=path[-1]
            grades=[]
            for g,fit in zip(end['beam'],end['fit'],strict=True):
                p=simulate(g,x)
                if fit[4]<0:p=8-p
                assert (p[:16]!=z[:16]).sum()==fit[1]
                grades.append(int((p[32:]==z[32:]).sum()))
            assert grades[0]==r['scores'][k][0]
            cnt['hits']+=grades[0]
            cnt['ceiling']+=max(grades)
            cnt['available']+=int(max(grades)==896)
            cnt['perfect']+=int(grades[0]==896)
            cnt['beam_same_hit_count']+=int(len(set(grades))==1)
            if grades[0]!=896:
                different=bool(end['fit'][0][1])
                cnt['missed_training' if different else 'fit_but_wrong']+=1
                cnt['errors_training' if different else 'errors_ambiguity']+=896-grades[0]
        print(k,dict(cnt))
    for a,b in [('later','replay'),('all32','pooled'),('double32','all32'),('later','all32'),('all32','locked32')]:
        delta=np.array([r['scores'][a][0]-r['scores'][b][0] for r in rows])/8.96
        ci=np.quantile(np.random.default_rng(9013).choice(delta,(20000,64)).mean(1),[.025,.975])
        print(a,b,round(delta.mean(),3),np.round(ci,3).tolist())
if __name__=='__main__':
    inspect(data())
