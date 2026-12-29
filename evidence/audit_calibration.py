"""Reconcile replayed purchases and score calibration without rerunning search."""
from audit_allocate import BASE, read, stat, np, json, recover


def judge(data, source):
    path, _, _ = recover(source, json.loads((BASE / 'allocate_lock.json').read_text()))
    arms = ('plain', 'local', 'repeated', 'neutral', 'others')
    assert len(data) == 16
    for i, (h, ref) in enumerate(zip(data, source)):
        assert h['i'] == i and len(h['rows']) == 4
        assert h['practice_cpu_total'] == data[0]['practice_cpu_total']
        assert np.isfinite([h['center'], h['spread']]).all() and min(h['spread']) >= .15
        assert 0 < h['cpu'] < np.inf
        for row, q in zip(h['rows'], ref['rows']):
            z = q.get('extension', q)
            assert row['ids'] == z['ids'] and row['loss']['plain'] == z['loss']
            assert set(row['loss']) == set(arms)
            for s in row['summary'].values():
                assert set(s) == set(arms)
                for note in s.values():
                    assert np.isfinite(list(note.values())).all()
                    assert 1 <= note['distinct'] <= 8 and 0 < note['peak'] <= 1.000001
    losses = {k: np.array([[r['loss'][k] for r in h['rows']] for h in data]) for k in arms}
    for v in losses.values():
        assert v.shape == (16,4,5) and np.isfinite(v).all() and v.min() >= 0
    assert np.array_equal(path,losses['plain'])
    def comparison(a,b):
        d = losses[b]-losses[a]
        return dict(curve=stat(d.mean((1,2))), last=stat(d[:,:,-1].mean(1)))
    return dict(mean={k:v.mean((0,1)).tolist() for k,v in losses.items()},
                regressions={k:int((v[:,:,-1]-v[:,:,1]>.1).sum()) for k,v in losses.items()},
                over_plain={k:comparison(k,'plain') for k in arms[1:]},
                local_over={k:comparison('local',k) for k in arms[2:]},
                old_failures=[dict(i=int(i),slot=int(j),loss={k:float(v[i,j,-1]) for k,v in losses.items()})
                              for i,j in np.argwhere(path[:,:,-1]-path[:,:,1]>.1)],
                practice_cpu=data[0]['practice_cpu_total'], target_cpu=sum(h['cpu'] for h in data),
                practice_fits=16*8*26880, target_fits=64*284192, fresh_graph_refits=64*5*5*8)


if __name__=='__main__':
    print(json.dumps(judge(read([BASE/'calibration_rows.jsonl']),read([BASE/'allocate.jsonl'])),
                     indent=1,allow_nan=False))
