import json,sys
from pathlib import Path
from statistics import mean

def read(path):
    d=list(map(json.loads,Path(path).read_text().splitlines()))
    assert len(d)==40
    by={}
    for k in dict.fromkeys(z['kind'] for z in d):
        rows=[z for z in d if z['kind']==k]
        assert len(rows)==8
        counts={arm:{field:sum(z['info'][arm][field] for z in rows) for field in rows[0]['info'][arm]}
                for arm in ('active','blocked')}
        table={arm:{n:[mean(z['scores'][arm][n][0] for z in rows),
                       sum(z['scores'][arm][n][1] for z in rows)] for n in budgets}
               for arm,budgets in rows[0]['scores'].items()}
        by[k]=dict(counts=counts,results=table)
    return by
if __name__=='__main__':print(json.dumps(read(sys.argv[1]),indent=1))
