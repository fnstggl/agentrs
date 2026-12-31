"""Full learned comparisons and placement of failures. No post-hoc exclusions."""
import numpy as np
from .records import (DESIGNS,FIRST,RULES,commit_once,pack,path,read,require,total,units)
from . import results
from .results import compare,mean


NAMES=('guide','identity','disabled','shuffle','zero','hundred','thousand',
       'local','alone','wider','rank','rerank','peak-guide')


def effects():
    r,i=results.primary(stages=('base','alt','guided'),reference='guided.guide',
                        extra={'guided':set(NAMES)})
    detail={}
    uses={}
    for b in DESIGNS:
        z=read('attain-'+b)
        cuts=read('cuts-'+b)
        receipts=read('buy-'+b)
        grades=read('grade-guided-'+b)
        fits=read('guided-'+b)
        fees=[]
        trials=[]
        for p in units():
            t=receipts[p]
            require(t['sha']==z[p]['sha']==cuts[p]['sha']==fits[p]['sha'],'aligned')
            for n in ('16','32'):
                actual=grades[p]['arms']['guide'][n]
                back=cuts[p]['marks']['arms']['restored'][n]
                require(all(actual[j]==back[j]for j in ('artifact','features','head','hits')),'restore')
                for m,v in cuts[p]['arms'].items():
                    score=cuts[p]['marks']['arms'][m][n]
                    fees.append(results.check(t,v,score,int(n)))
                trial=z[p]['scores'][n]['rows']
                require(set(trial)==set(NAMES),'coverage')
                for m,v in trial.items():
                    item=grades[p]['arms'][m+('-cold'if n=='32'else '')][n]
                    require(v['deployed']==item['q'],'endpoint')
                require(trial['rank']['sha']==trial['guide']['sha']==trial['identity']['sha'] and
                        trial['rerank']['sha']==trial['disabled']['sha'] and
                        trial['alone']['sha']==trial['peak-guide']['sha'],'held set')
            trials.extend(v['cost']for m,v in fits[p]['arms'].items()
                          if m.removesuffix('-cold')not in ('rank','rerank','peak-guide'))
        uses[b]=dict(cuts=len(fees),peak=max(v['cpu']for v in fees),
                     attainable=total(*(v['cost'] for s in z.values()for v in s['scores'].values())),
                     fitting=total(*trials))
        for k in RULES:
            keys=[(j,k)for j in range(FIRST,FIRST+8)]
            a=r['table'][b][k]
            for n in ('16','32'):
                key=b+'/'+k+'/'+n
                rows=detail[key]={}
                fields=[z[p]['scores'][n]['rows']for p in keys]
                for m in NAMES:
                    vals=[v[m]for v in fields]
                    attainable=[v['attainable']/2048 for v in vals]
                    chosen=[v['deployed']for v in vals]
                    rows[m]=dict(quality=mean(chosen),exact=sum(v['exact']for v in vals),
                                 groups=sum(v['groups']for v in vals),
                                 other=sum(v['different']for v in vals),
                                 changed=sum(v['behavior']for v in vals),
                                 unique=mean([v['unique']for v in vals]),
                                 hindsight=mean(attainable),prices=mean([v['conditional']/2048 for v in vals]))
                    if m!='guide':
                        i[key+'/generation/'+m]=compare([v['guide']['attainable']/2048 for v in fields],
                                                        attainable)
                values={m:[cuts[p]['marks']['arms'][m][n]['q']for p in keys]
                        for m in ('cut','sham','restored')}
                values['intact']=a['guided.guide'][n]['scores']
                values['library']=a['base.library'][n]['scores']
                rows['causal']={m:mean(v)for m,v in values.items()}
                for l,h in (('intact','cut'),('sham','cut'),('intact','sham'),
                            ('restored','intact'),('cut','library')):
                    i[key+'/'+l+'/'+h]=compare(values[l],values[h])
    require(len(i)<=results.FAMILY and all(v['lower']<=0<=v['upper']for v in i.values()),'cluster')
    r.update(coverage=detail,uses=uses,comparisons=len(i))
    return r,i


if __name__=='__main__':
    r,i=effects()
    commit_once(path('learned'),pack(r))
    commit_once(path('differences'),pack(i))
    print(r['grades'],r['failed'],r['comparisons'])
    for b in DESIGNS:
        for k in RULES[-2:]:
            rows=r['coverage'][b+'/'+k+'/16']
            print(b,k,*(round(rows[m]['quality'],4)for m in ('guide','disabled','shuffle')),
                  *(round(rows[m]['hindsight'],4)for m in ('guide','disabled','shuffle')),
                  *(round(v,4)for v in rows['causal'].values()))
