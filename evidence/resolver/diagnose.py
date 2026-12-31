"""Read all outcomes without using a positive response to choose a program."""
from statistics import mean
from math import comb,sqrt,log,ceil
from work.route import canonical,digest,require,commit_once
from .collect import ROOT,file,read,host
from changeover.result import timing


def outcomes():
    out={}
    sources={}
    methods=0
    for stage in ('late','recipient'):
        trials=read(stage,'tests')
        t=read('grade-'+stage,'tests')
        for a in (stage,'grade-'+stage):
            path=file(a,'tests')
            sources[path.name]=digest(path.read_bytes())
        names=list(next(iter(t.values()))['rows'])
        methods+=comb(len(names),2)
        obj={}
        for k in host.LAWS:
            cases=[q for q in t if q[1]==k]
            table={}
            for a in names:
                col=[t[q]['rows'][a] for q in cases]
                z=[x['credit'] for x in col]
                table[a]=dict(quality=mean(z),by_group=z,hits=sum(x['hits'] for x in col),
                              failures=sum(not x['eligible'] for x in col))
            obj[k]=dict(table=table)
            if stage=='late':
                obj[k]['first']= [next(iter(t[q]['positive']),None) for q in cases]
                obj[k]['last_effect']={a:sum(t[q]['rows'][a]['pred']!=t[q]['rows']['actual']['pred']
                                           for q in cases) for a in ('muted','changed','fresh','frozen')}
            else:
                for a in names:
                    r=[trials[q]['fits'][a]['record'] for q in cases]
                    table[a].update(packet=[u['packet'] for u in r],use=[u['weight'] for u in r])
                obj[k]['transfer_points']={a:100*(table[a]['quality']-table['none']['quality'])
                                           for a in names}
        work=dict(buy=timing(z['cost'] for z in trials.values()),
                  grade=timing(z['cost'] for z in t.values()))
        if stage=='late':
            work.update(solver=timing(q['solver'] for q in trials.values()),
                     actions={key:sum(v['tapes'][key]['bill']['actions'] for v in trials.values())
                            for key in next(iter(trials.values()))['tapes']})
        else:
            work.update(solver=timing(w['cost'] for v in trials.values() for w in v['fits'].values()),
                     actions=sum(v['tape']['bill']['actions'] for v in trials.values()),
                     transmitter=timing(v['send'] for v in trials.values()),
                     messages=sum(v['bytes'] for v in trials.values()))
        out[stage]=dict(laws=obj,work=work)
    M=methods*5
    return dict(**out,sources=sources,comparisons=M,radius=sqrt(2*log(40*M)/4),
                clusters=4,minimum_for_radius_02=ceil(2*log(40*M)/.02**2))


if __name__=='__main__':
    d=outcomes()
    commit_once(ROOT/'diagnosis.json',canonical(d)+b'\n')
    print(d['comparisons'],d['radius'],d['minimum_for_radius_02'])
    for a in ('late','recipient'):
        print(a,d[a]['work'])
    for k in ('Choose','Revise'):
        t=d['recipient']['laws'][k]
        print(k,t['transfer_points'],t['table']['intact']['packet'],t['table']['intact']['use'])
        print(d['late']['laws'][k]['last_effect'])
