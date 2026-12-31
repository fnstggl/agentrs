"""Apply the independent assembly readers to the four added histories."""
from math import log,sqrt
from pathlib import Path
import sys,json
from joints.review import joint_grades as vm, joint_lineage as lineage, joint_learn as learned
from joints.review import joint_selection as select
if __package__:
    from . import seek_math as m
else:
    import seek_math as m
s,h,require=m.s,m.h,m.require
BUYERS=(*s.BUYERS,*m.ARMS)
METHODS=(*learned.ARMS,*learned.PRIOR)
N=len(METHODS)
WITHIN=len(s.LAWS)*len(BUYERS)*(N*(N-1)+2*N*(2*N-1))
BETWEEN=len(s.LAWS)*N*len(BUYERS)*(len(BUYERS)-1)*5
FAMILY=WITHIN+BETWEEN
RADIUS=sqrt(2*log(2*FAMILY/.05)/len(s.GROUPS))


def pool(folder):
    common=json.loads((folder/'common.json').read_bytes())
    records={b:h.read(folder,'tapes',b) for b in BUYERS}
    require(common['tapes']=={b:s.sha(h.rawfile(folder,'tapes',b).read_bytes()) for b in BUYERS}
            and common['goals']==s.sha(h.rawfile(folder,'goals').read_bytes()),'pool digest')
    result=h.pool(folder,records)
    drop=sum(len(p['excluded']) for p in result['pools'])
    require(common['overlaps']==drop==0,'new overlap')
    return dict(common=s.sha(common),exclusions=drop,held=result['receipts'],
                sizes=[v['unique_paid'] for v in result['pools']])


def check(folder,b):
    require(b in m.ARMS,'buyer')
    fit=select.audit(folder,b)
    orig=vm.audit(folder,b)
    link=lineage.genealogy(folder,b)
    outcomes=learned.inspect(folder,b,RADIUS)
    q=outcomes['commitments']
    require(orig['archives'][2]==q['prior'] and orig['archives'][3]==q['goals']
            and orig['archives'][0]==q['tape'],'provenance')
    peak=max(orig['max_grade'],outcomes['max_error']['score'])
    price=max(orig['max_head'],outcomes['max_error']['head'])
    invalid=sum(sum(outcomes['laws'][k]['methods'][a]['invalid'])
        for a in learned.ARMS for k in s.LAWS)+sum(sum(v['failures'])
        for table in orig['table'].values() for v in table.values())
    masks={k:{'live':outcomes['laws'][k]['methods']['live'],
              'challenge':orig['table']['challenge'][k],
              'cuts':outcomes['laws'][k]['edits'],
              'retention':link['binding'][k]} for k in s.LAWS[3:]}
    return dict(original=s.sha(orig),learning=s.sha(outcomes),replay=s.sha(link),selection=s.sha(fit),
        grade_error=peak,head_error=price,invalid=invalid,
        work=dict(prior=orig['costs'],learned=outcomes['fit_costs'],prior_grade=orig['application'],
             learned_grade=outcomes['application'],prior_setup=fit['setup'],learned_setup=link['setups'],
             identity=link['replay']),
        vm=outcomes['max_graph'],masks=masks)


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('joints')
    programs=sys.argv[2:] or m.ARMS
    count=len(programs)*len(h.KEYS)*N
    report=dict(pool=pool(folder),arms=N,exports=2*count,fits=3*count,held=3*count*256,
                radius=RADIUS,buyers={b:check(folder,b) for b in programs})
    print(s.canonical(report).decode())
