from lab.merge_writer import *
from .host import ALL
import time
def main():
    t=time.process_time()
    net,loss=train(21)
    print('train cpu',time.process_time()-t,'loss',np.mean(loss[:30]),np.mean(loss[-30:]))
    rng=np.random.default_rng(71)
    for d in range(3,7):
        F,Y=lessons(rng,d,256,16)
        L=logits(F,net)
        print('arity',d,'learned first merge',np.mean(Y[np.arange(len(Y)),L.argmax(1)]>0),
              'blind',(Y>0).mean())
    assert np.array_equal(ALL,inputs(np.arange(4096)))
if __name__=='__main__':main()
