from lab.cofactors import *
from counts.recheck import statement,deck
import time,sqlite3
def run():
    t=time.process_time()
    codes=grammar()
    print('tables',len(codes),time.process_time()-t,flush=True)
    with sqlite3.connect(':memory:') as db:
        db.execute('create table events(id integer)')
        for seed in range(330,334):
            X=deck(seed+533000,16)
            test='select count(*) from events where '+statement(seed,'parity')
            y=[]
            for row in X:
                db.execute('delete from events')
                db.executemany('insert into events values (?)',[(i,) for i in row])
                y.append(db.execute(test).fetchone()[0])
            st=time.process_time()
            w=Counter()
            ms=enumerate_programs(X[:12],y[:12],codes,w)
            survivors=[m for m in ms if np.array_equal(forecast(m,np.asarray(X)),y)]
            print(seed,len(ms),len(survivors),survivors[:1],w,time.process_time()-st,flush=True)
if __name__=='__main__':run()
