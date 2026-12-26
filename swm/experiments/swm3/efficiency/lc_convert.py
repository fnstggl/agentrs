"""Stream LCBench data_2k.json (inside the zip) into one compact .npz per dataset. Usage: python -I lc_convert.py ZIP OUTDIR"""
import json, re, subprocess, sys
from pathlib import Path
import numpy as np
ZIP, OUT = sys.argv[1], Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
M = ['time', 'Train/loss', 'Train/train_accuracy', 'Train/val_accuracy', 'Train/train_cross_entropy', 'Train/val_cross_entropy', 'Train/train_balanced_accuracy',
     'Train/val_balanced_accuracy', 'Train/test_result', 'Train/test_cross_entropy', 'Train/test_balanced_accuracy', 'Train/gradient_max', 'Train/gradient_mean',
     'Train/gradient_median', 'Train/gradient_std', 'Train/gradient_q10', 'Train/gradient_q25', 'Train/gradient_q75', 'Train/gradient_q90', 'Train/gradient_norm', 'Train/lr']
M += [f'Train/layer_wise_gradient_{s}_layer_{l}' for l in range(4) for s in ('max', 'mean', 'median', 'std', 'q10', 'q25', 'q75', 'q90')]
HP = ['batch_size', 'learning_rate', 'momentum', 'weight_decay', 'num_layers', 'max_units', 'max_dropout']
FIN = ['final_val_accuracy', 'final_test_accuracy', 'final_val_balanced_accuracy', 'final_test_balanced_accuracy', 'final_val_cross_entropy', 'model_parameters', 'instances', 'classes', 'features']
dec, pat = json.JSONDecoder(), re.compile(r'"(\d+)": \{"log": ')
p = subprocess.Popen(['unzip', '-p', ZIP], stdout=subprocess.PIPE)
buf, pos, name, rows, done = '', 0, None, [], 0
def flush():
    global rows
    if name and rows:
        ids = np.array([r[0] for r in rows]); hp = np.array([r[1] for r in rows], dtype=np.float64)
        cur = np.stack([r[2] for r in rows]).astype(np.float32); fin = np.array([r[3] for r in rows], dtype=np.float64)
        np.savez_compressed(OUT / f'{name}.npz', ids=ids, hp=hp, curves=cur, final=fin, metrics=np.array(M), hps=np.array(HP), finals=np.array(FIN))
        print(name, len(rows), cur.shape, flush=True)
    rows = []
eof = False
while True:
    m = pat.search(buf, pos)
    if m is None or len(buf) - m.end() < 400000:
        if eof and m is None:
            break
        if not eof:
            chunk = p.stdout.read(1 << 25)
            if not chunk:
                eof = True
            buf = buf[pos:] + chunk.decode(); pos = 0
            continue
    before = buf[max(0, m.start() - 300):m.start()].rstrip()
    nm = re.search(r'"([^"]+)": \{$', before)
    if nm:
        flush(); name = nm[1]
    try:
        obj, end = dec.raw_decode(buf, m.end() - len('{"log": ') )
    except ValueError:
        if eof:
            raise
        chunk = p.stdout.read(1 << 25); buf = buf[pos:] + chunk.decode(); pos = 0; eof = not chunk; continue
    lg, cf, rs = obj['log'], obj['config'], obj['results']
    cur = np.full((52, len(M)), np.nan, dtype=np.float32)
    for j, k in enumerate(M):
        v = lg.get(k)
        if v is not None:
            v = np.array(v, dtype=np.float64)[:52]; cur[:len(v), j] = v
    rows.append((int(m[1]), [float(cf[h]) for h in HP], cur, [float(rs.get(k, np.nan)) for k in FIN]))
    pos = end
flush(); print('done')
