"""Coupled propagation, capacity, endpoint-reversal and restoration tests."""
from .records import read,archive,measure,require,digest,canonical
from .solve import emit
from .exchange import plus


def unit(t,f):
    v = f['arms']['joint']
    require(t['sha']==f['sha']==digest(canonical([t['x'],t['y']])),'history')
    out = {}
    for label,edit in [('intact','intact'),('merge','propagate'),('spare','spare'),
                       ('sham','sham'),('restore','intact')]:
        if v['kind']=='single' or (edit=='spare' and v['kind']!='fill'):
            edit = 'intact'
        a,fee = measure(emit,v['kind'],v['jobs'],edit)
        require((v['raw']==a['raw'])==(edit=='intact'),'intervention')
        out[label] = dict(a,cost=plus(v['fit'],fee),fit=v['fit'],emission=fee)
    require(out['restore']['raw']==v['raw'],'restored')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=out)


if __name__=='__main__':
    tapes = read('tapes-two')
    source = read('joint-two')
    archive('cuts-two',lambda g,k:unit(tapes[g,k],source[g,k]))
