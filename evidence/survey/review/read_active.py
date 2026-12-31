"""Apply the independent survey release readers to the six additional buys."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import torch
if __package__:
    from . import survey_math as a,read_survey as u,read_investigate as b,read_deploy as d
    from . import read_waypoint as w,read_project as p,read_fields as f,read_phase as h
    from . import read_relations as r,read_calibration as c
else:
    import survey_math as a,read_survey as u,read_investigate as b,read_deploy as d
    import read_waypoint as w,read_project as p,read_fields as f,read_phase as h
    import read_relations as r,read_calibration as c


def compare(root,buyer,goals,calibration,weights):
    tapes,learn,fits,grades=[u.archive(root,v+'-'+buyer) for v in ('tapes','learn','relation','grade-relation')]
    stats=Counter()
    rows=defaultdict(lambda:defaultdict(list))
    bills=defaultdict(list)
    examples={}
    summaries=defaultdict(list)
    for i,(t,g,old,x,y) in enumerate(zip(tapes,goals,learn,fits,grades,strict=True)):
        r.receipt(t,g,old,x,y,calibration[i//5],weights,stats,rows,examples,bills,summaries)
    cost={k:r.charges(v) for k,v in bills.items()}
    totals={key:{s:sum(values) for s,values in dct.items()} for key,dct in rows.items()}
    return dict(stats=stats,totals=totals,sha_examples=a.sha(examples),rows=a.sha(rows),
                bills=cost,fits=a.sha(fits),grades=a.sha(grades))


def run(root,buyers,weights):
    seals=w.hashes(root)
    goals=u.read_goals(root)
    cal=c.calibration(root)
    results={}
    for name in buyers:
        data={stage:d.stage_receipt(root,name,goals,stage,False) for stage in ('plain','rival')}
        data['fields']=f.review(root,name)
        data['phase']=h.replay(root,name,goals)
        data['project']=p.review(root,name,goals)
        data['learn']=w.read(root,name,goals,seals,weights)
        data['relation']=compare(root,name,goals,cal,weights)
        output={}
        for k,fragment in data.items():
            stats=fragment.get('counts',fragment.get('stats',{}))
            output[k]=dict(sha=a.sha(fragment),records=stats.get('artifacts',stats.get('programs',stats.get('eligible',0))),
                           readouts=stats.get('readouts',stats.get('grades',stats.get('metrics',0))),eligible=stats.get('eligible',0))
        results[name]=dict(checks=output,extra_cpu=data['relation']['bills']['extra']['cpu'],
                           shared_project_cpu=data['project']['nominal_fit_cpu'],
                           relation=data['relation']['totals'])
    return results


if __name__=='__main__':
    p1=argparse.ArgumentParser()
    p1.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p1.add_argument('--weights',type=Path,required=True)
    p1.add_argument('--buyers',choices=b.BUYERS,nargs='+',default=b.BUYERS)
    flags=p1.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(a.canonical(run(flags.root,flags.buyers,flags.weights)).decode())
