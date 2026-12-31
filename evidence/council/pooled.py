"""Carry all three selection rules through the same full cold search."""
from lab.council import build
from .records import measure, require
from .rival import solve_report


def pooled(tape):
    arms = {}
    for n,tag in ((16,''),(32,'-cold')):
        (best,work),common = measure(solve_report,tape['x'][:n],tape['y'][:n])
        require(list(best)==work['project'],'projection')
        for label,key in [('projected','project'),('map','map'),('point','joint_point')]:
            appeal,ranks = work[key]
            raw,fee = measure(lambda:build(appeal,ranks).dump())
            cost = {k:fee[k]+common[k] for k in ('cpu','wall')}
            cost['kib'] = max(fee['kib'],common['kib'])
            arms[label+tag] = dict(appeal=appeal,ranks=ranks,raw=raw,cost=cost,
                                   shared=common,emission=fee,work=work)
    return arms
