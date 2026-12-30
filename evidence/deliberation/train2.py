import json,time
from quotient import tuition
import numpy as np

def load2():
    with open('heads.json') as fp:
        return [[np.array(v) for v in h] for h in json.load(fp)]

if __name__=='__main__':
    s=time.process_time()
    h,b,ledger=tuition(768)
    with open('heads.json','x') as fp:
        print(json.dumps([[a.tolist() for a in m] for m in (h,b)],separators=(',',':')),file=fp)
    print(768,ledger,time.process_time()-s)
