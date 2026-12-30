"""Reconstruct development tables. Cannot issue an acceptance receipt."""
import argparse
import json
import numpy as np
from . import experiment, verify, records, host

MAIN = "live cold cut sham restore fixed shuffled random single revise_32 cold_32 fixed_32".split()
MORE = "equiv equiv_shuffle equiv_fixed full faces uniform repeat equiv_32 equiv_shuffle_32 equiv_fixed_32 full_32 faces_32 uniform_32".split()
POL = ["variance","entropy","blind"]
ALT = ["learned","credit","planning","fixed","shuffled"]

def bucket(row):
    k=row['target']
    if k in host.GROUPS['structural'] and k!=row['source']:
        return "mismatch"
    return k

def table(data):
    rng=np.random.default_rng(920)
    groups=[]
    for active in (True,False):
        for n in (16,32):
            for k in ("scope","rollback","mismatch","unchanged","relabel"):
                rows=[r for r in data if r['active']==active and r['donor_cap']==n and bucket(r)==k]
                stats={a:sum(r['scores'][a] for r in rows)/(1016*len(rows)) for a in rows[0]['scores']}
                deltas=np.array([np.mean([r['scores']['live']-r['scores']['fresh'] for r in rows if r['seed']==s])
                          for s in range(300,332)])/1016
                ci=np.quantile(rng.choice(deltas,size=(10000,32)).mean(axis=1),[.025,.975])
                groups.append(dict(active=active,source_n=n,kind=k,deployments=len(rows),
                    rates=stats,diff=float(deltas.mean()),unadjusted_description_only=ci.tolist(),
                    vetoed=sum(r['gate']>0 and r['errors']>0 for r in rows)))
    return groups

def panels(a):
    from . import scope
    if scope.analyze()!=json.loads((records.HERE.parent/'scope_results.json').read_text()):
        raise ValueError("scope screen changed")
    outs={}
    for name,pols,docs,arms in [('panel1',POL,True,MAIN),('final1',POL,False,MAIN+MORE),
                                 ('final2',ALT,False,MAIN+MORE)]:
        keys=list(experiment.rows(pols, range(200,216), docs))
        out=verify.audit(a[name],keys,arms)
        print(name,out['records'],"audited",flush=True)
        outs[name]=out
    for label,report in [('transfer',verify.audit_transfer(a['transfer'],a['panel1'])),
                         ('reuse',verify.audit_reuse(a['reuse']))]:
        print(label,len(a[label]),"audited")
    for key in ('final1','final2'):
        for g in outs[key]['groups']:
            if g['kind'] not in ('rollback','scope'):continue
            if g['arm']=='equiv' and g['cap']==16 or g['policy']=='entropy' and g['arm'] in (
                    'full','full_32','equiv_32','equiv_fixed_32','revise_32','equiv'):
                print(g['kind'],g['policy'],g['cap'],g['arm'],
                    round(g['excluded_correct']/g['excluded_total'],5),
                    'held relevant settings x nuisance copies',g['novel_correct'],g['novel_total'])

def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',help='fresh folder from reproduce.sh, default to published records')
    parser.add_argument('--panels',action='store_true',help='also check development arms with the VM')
    options=parser.parse_args()
    a=records.collect(options.run) if options.run else records.load()
    if options.panels: panels(a)
    from .audit_live import audit_live
    audit_live(a['live'])
    print('Live eight-response regression, paired by wiring. Units are percentage points.')
    print('active donor target live fresh accept wrong consistent diff exploratory95 vetoes')
    for g in table(a['live']):
        print(g['active'],g['source_n'],g['kind'],
              *[round(g['rates'][k]*100,2) for k in ('live','fresh','always','wrong','consistent')],
              round(g['diff']*100,2), np.round(np.array(g['unadjusted_description_only'])*100,2),g['vetoed'])
    print('Development only. No human, general learning, efficiency or gate claim.')

if __name__=='__main__':
    run()
