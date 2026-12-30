"""Development examiner. SQLite windows. No calls into the hypothesis interpreter."""
import sqlite3
import numpy as np

def query(system,variant,fields,rows):
    a,b,c,d,e=['((v>>'+str(int(j))+')&1)' for j in fields]
    key={'steady':'0','relabel':'0',
         'switch':f'(CASE WHEN {a} THEN ({b} & {c}) ELSE ({d} | {e}) END)',
         'range':f'(({a}+{b}+{c}+{d}+{e}) BETWEEN 2 AND 3)'}[variant]
    sign=-1 if variant=='relabel' else 1
    op={'sum':'sum(i)','prior':'lag(i,1,0)'}[system]
    sql=f'''SELECT {sign}*{op} OVER (PARTITION BY id, {key}
       ORDER BY i ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
       FROM tape ORDER BY id,i'''
    conn=sqlite3.connect(':memory:')
    try:
        conn.execute('CREATE TABLE tape(id INTEGER,i INTEGER,v INTEGER)')
        conn.executemany('INSERT INTO tape VALUES (?,?,?)',
                         ((k,i,int(v)) for k,w in enumerate(rows) for i,v in enumerate(w,1)))
        return np.array([v for v, in conn.execute(sql)]).reshape(len(rows),-1)
    finally:
        conn.close()
