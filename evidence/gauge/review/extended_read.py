"""Review all conventional, learned and Preserve releases on the additional buyers."""
from collections import Counter
from pathlib import Path
import argparse
import torch
from gauge.review import gauge_source as s,gauge_vm as vm
from gauge.review import induct_read as i,induct_state as h,preserve_read as p,preserve_bank as b
if __package__:
    from . import extended_work as w
else:
    import extended_work as w


def run(cache,buyers):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    emitters={(g,m):h.load(cache/'prior',g,m) for g in range(8) for m in h.SNAP}
    ranks={g:b.load(cache/'ranking',g) for g in range(8)}
    summary=s.goals()
    goals=s.read('goals')
    all_cols={}
    out={}
    total=Counter()
    controls=Counter()
    sizes=Counter()
    for buyer in buyers:
        checks=w.checks(buyer)
        fit=vm.read(buyer)
        first=i.panel(buyer,goals,emitters)
        final=p.panel(buyer,goals,ranks)
        cells,charges,cuts,same,columns=w.scorecard(buyer)
        s.check(len(columns)==5*(23+33+39),'coverage')
        all_cols.update(columns)
        total.update(checks)
        sizes.update(cuts)
        for stage,record in (('fit',fit),('learn',first),('preserve',final)):
            for name,v in record['counts'].items():
                total[stage+'_'+name]+=v
            for key,detail in record.get('edits',{}).items():
                for label,v in detail.items():
                    controls[stage+'_'+key+'_'+label]+=v
        out[buyer]=dict(fit=s.sha(fit),learn=s.sha(first),preserve=s.sha(final),
            bill=s.sha(charges),scores=s.sha(columns),freeze=same,
            peak={k:[v['maximum'],v['peak']] for k,v in charges.items()
                  if k=='buy' or k.endswith('-arm')},changed=w.scientific(cells))
    paired={}
    if 'horizon' in buyers:
        for k in ('Filter','Flux'):
            for horizon,cap,tag in w.HORIZONS:
                suffix='/'+k+'/'+cap+'/preserve-both'+tag
                key=k+'/'+horizon
                paired[key]={a:w.effect(all_cols['horizon'+suffix]['group'],all_cols[a+suffix]['group'])
                             for a in buyers if a!='horizon'}
    return dict(counts=total,interventions=controls,unmatched_sizes=sizes,goals=summary,
                panels=out,all_scores=s.sha(all_cols),horizon_minus=paired)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--cache',type=Path,default=Path('work/.cache/gauge'))
    ap.add_argument('--buyers',nargs='+',choices=w.BUYERS,default=w.BUYERS)
    flags=ap.parse_args()
    print(s.canonical(run(flags.cache,flags.buyers)).decode())
