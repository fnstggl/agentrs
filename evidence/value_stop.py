"""Predict the value of four more observations from out-of-fold trajectories."""
import json,numpy as np
rows=[json.loads(s) for s in open('value_stops.jsonl')]
assert [r['id'] for r in rows]==list(range(9100,9196))
z=[v for r in rows for v in r['z']]
x=np.array([v['signals'] for v in z])
gain=np.array([v['four']-v['eight'] for v in z])
# Robust training target. All untruncated losses still count in evaluation.
y=np.clip(gain,-.10,.10)
penalty=np.eye(8)*1.5
penalty[0,0]=0
w=np.linalg.solve(x.T@x+penalty,x.T@y)
print(json.dumps(dict(weights=w.tolist(),price=.003,mean=gain.mean(),stop=int((x@w<=.012).sum()),
      seconds=sum(v['ms'] for v in z)/1000),indent=1))
