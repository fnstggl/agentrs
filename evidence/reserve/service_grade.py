"""Reread service replies without a live program factory."""
from .service import CAPS,METHODS
from .grade import assess
from .records import archive,read,digest,canonical,measure,require,eligible
from .port import prices


def grade(t,goal,records):
    out = {}
    for cadence,steps in [('stream',CAPS),('once',(32,))]:
        result = {}
        for m in METHODS:
            row = records[cadence,m]
            require(row['sha']==t['sha'] and row['mode']==cadence and row['method']==m,'unit')
            result[m] = {}
            total = 0.
            for n in steps:
                item = row['records'][str(n)]
                x,y = t['x'][:n],t['y'][:n]
                require(item['observed']==digest(canonical([x,y])) and item['prices']==prices(n),'prefix')
                total += item['cost']['cpu']
                ok = eligible(t['cost'],10) and total<=5*len(steps) and eligible(item['cost'])
                require(item['cumulative']==total and item['ok']==ok,'cap')
                program = item['program']
                require(item['reply']==digest(canonical(program)),'commitment')
                value,fee = measure(assess,program['graph']['raw'],x,y,goal,ok)
                require(value['head']==program['head'],'service head')
                result[m][n] = dict(value,cost=fee)
        for n in steps:
            for m in ('cache','replay'):
                require(records[cadence,m]['records'][str(n)]['reply']==
                        records[cadence,'retain']['records'][str(n)]['reply'],'equivalent cache')
        out[cadence] = result
    return dict(g=t['g'],k=t['k'],sha=t['sha'],results=out)


if __name__=='__main__':
    data,goals = read('tapes-two'),read('goals')
    tables = {(c,m):read('service-'+m+'-'+c) for m in METHODS for c in ('stream','once')}
    archive('service-results',lambda g,k:grade(data[g,k],goals[g,k],
                                               {k_:v[g,k] for k_,v in tables.items()}))
