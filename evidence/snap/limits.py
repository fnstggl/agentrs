"""Can reordering an unchanged set of programs meet the second deadline?"""
from .records import read,DESIGNS,RULES,require,commit_once,path,pack
from .results import compare


def bound(name,k):
    data=read('reach-'+name)
    ordinary=read('grade-base-'+name)
    alt=read('grade-alt-'+name)
    rows=[]
    for key,z in data.items():
        if key[1]!=k:
            continue
        peers={}
        for stage,all_grades in (('base',ordinary),('alt',alt)):
            for m,u in all_grades[key]['arms'].items():
                if m.endswith('-cold') and m!='identity-cold':
                    peers[stage+'/'+m]=u['32']['q']
        table={}
        for bank in ('consensus','whole'):
            r=z['checks'][bank]
            # Allow the examiner to use true goals and either polarity.
            hi=max(max(r['held']),1-min(r['held']))
            table[bank]=dict(actual=r['actual'],same_error=r['best_tied'],possible=r['attainable'],
                             arbitrary_sign=hi)
        rows.append(dict(g=key[0],competitors=peers,banks=table))
    bounds={}
    for m in rows[0]['competitors']:
        q=[r['competitors'][m]for r in rows]
        for f in ('consensus','merged'):
            upper=[max(v['arbitrary_sign']for t,v in r['banks'].items()if t==f or f=='merged')for r in rows]
            bounds[f+'/'+m]=compare(upper,q)
    return dict(rows=rows,limits=bounds)


if __name__=='__main__':
    report={b:{k:bound(b,k)for k in RULES}for b in DESIGNS}
    commit_once(path('limits'),pack(report))
    for b,u in report.items():
        for k in RULES[-2:]:
            a=u[k]
            key,val=min(((label,d['difference_pp'])for label,d in a['limits'].items()
                         if label.startswith('consensus/')), key=lambda item:item[1])
            print(b,k,key,round(val,3))
