"""Diagnostic interventions on frozen computations, retaining both successes and failures."""
import json
from pathlib import Path
import numpy as np

rows=[json.loads(s) for s in Path(__file__).with_name("probe_cross.jsonl").read_text().splitlines()]
assert [v['id'] for v in rows]==list(range(700,796))
out={}
for k in ['linked','shifted']:
    out[k]={}
    for n in ['5','8']:
        r=[v[k][n] for v in rows]
        A={a:np.array([v[a] for v in r]) for a in r[0]}
        # Average the two intervention orders. Graph selection includes its own
        # purchases. At 32, every graph receives identical readout data.
        estimates={a:v.mean(axis=0).tolist() for a,v in A.items()}
        component=.5*(A['short']-A['giveFull']+A['giveShort']-A['full'])
        decisions=.5*(A['short']-A['giveShort']+A['giveFull']-A['full'])
        excess=A['short']-A['full']
        np.testing.assert_allclose(component+decisions,excess,atol=1e-12)
        estimates.update(component=component.mean(0).tolist(),decisions=decisions.mean(0).tolist(),
             excess=excess.mean(0).tolist(),oracle_gap=(A['lockedShort']-A['lockedFull']).mean(0).tolist())
        out[k][n]=estimates
print(json.dumps(out,indent=2))
