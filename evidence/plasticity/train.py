import time,json
from lessons import optimize
t=time.process_time()
w,records=optimize(78230,48,16,160)
with open('prior.json','x') as f:
    print(json.dumps(dict(weights=w.tolist(),trials=records,cpu=time.process_time()-t)),file=f)
print(w,time.process_time()-t)
