"""A shortest fresh-input collision and a denial error on the same frozen program."""
from lab.graph import Program
from .records import FIRST,read,canonical,require
from .compile import emit
from . import host


def witness():
    key=FIRST+6,'Hold'
    source=read('mix-corrected')[key]['arms']['live']
    mark=read('grade-mix-corrected')[key]['arms']['live']['32']
    rival=read('grade-challenge-corrected')[key]['arms']['rival-cold']['32']
    require(mark['artifact']==source['sha'] and source['spec'][0]==-1,'freeze')
    d=host.device(*key)
    oracle=emit(host.reference(d))
    out=[]
    for prefix in ([7,29,3],[8,29,3],[3,29,3,29,3,28,3]):
        actual=Program.load(source['raw']).run(prefix)[::2]
        exact=Program.load(oracle['raw']).run(prefix)[::2]
        out.append(dict(stream=prefix,forecast=[mark['head']*v for v in actual],
                        reference=[d['sign']*v for v in exact]))
    require(out[0]['forecast']==out[1]['forecast']==[0,-2]
            and out[0]['reference']==[0,2] and out[1]['reference']==[0,-4]
            and out[2]['forecast']==[0,-4,-6,-4] and out[2]['reference']==[0,-4,-6,-6],
            'two mistakes')
    return dict(g=key[0],rule=key[1],sha=source['sha'],head=mark['head'],q=mark['q'],
                cold=rival['q'],examples=out)


if __name__=='__main__':
    print(canonical(witness()).decode())
