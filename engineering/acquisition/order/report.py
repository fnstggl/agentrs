"""Recover all means and pairs from fresh runs. Use the same includes in both arms."""
from pathlib import Path
import json
import csv
import sys
import numpy as np
from probe import PREFIXES, ARMS


def paired(a, z=1.96):
    m = a.mean()
    u = z*a.std(ddof=1)/np.sqrt(len(a))
    return np.array([m,m-u,m+u]).round(5).tolist()


def means(arr):
    return dict(zip(ARMS, arr.mean(0).round(5).tolist()))


def compact(root, rows, data):
    basic = ("seed", "independent", "style", "places", "channels", "noise", "classes")
    with (root/"probe.tsv").open("w") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow([*basic, *[f"{a}_{n}" for n in PREFIXES for a in ARMS],
                    *[f"cpu_{a}" for a in ARMS]])
        for q in rows:
            w.writerow([*[q[k] for k in basic], *[q["loss"][str(n)][a] for n in PREFIXES for a in ARMS],
                        *[q["cpu_s"][a] for a in ARMS]])
    with (root/"transfer.tsv").open("w") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        fields = [(family, m, t) for family in ("order", "codebook") for m in ("8","32")
                  for t in ("0","4","16","64","scrambled")]
        w.writerow(["stream","seed", *["_".join(t) for t in fields], "cumulative_cpu"])
        for q in data:
            w.writerow([q["stream"],q["seed"],*[q["losses"][fam][m][t] for fam,m,t in fields],q["cumulative_cpu"]])


def recover(root):
    rows, data = [], []
    with (root/"probe.tsv").open() as f:
        for q in csv.DictReader(f, delimiter="\t"):
            rows.append(dict(seed=int(q["seed"]), independent=q["independent"]=="True", classes=int(q["classes"]),
                             loss={str(n):{a:float(q[f"{a}_{n}"]) for a in ARMS} for n in PREFIXES},
                             cpu_s={a:float(q["cpu_"+a]) for a in ARMS}))
    with (root/"transfer.tsv").open() as f:
        for q in csv.DictReader(f, delimiter="\t"):
            losses = {fam:{m:{t:float(q[f"{fam}_{m}_{t}"]) for t in ("0","4","16","64","scrambled")}
                           for m in ("8","32")} for fam in ("order","codebook")}
            data.append(dict(stream=int(q["stream"]),seed=int(q["seed"]),losses=losses,cumulative_cpu=float(q["cumulative_cpu"])))
    return rows, data


def main(prefix='.', verify=False):
    root = Path(prefix)
    if verify:
        rows, data = recover(root)
    else:
        rows = [json.loads(q) for q in (root/'draws.jsonl').read_text().splitlines()]
        data = [json.loads(q) for q in (root/'transfer.jsonl').read_text().splitlines()]
    out = {}
    assert {(q['seed'], q['independent']) for q in rows} == {
        (k,v) for k in range(49101,49149) for v in (False,True)} and len(rows)==96
    for independent in [False,True]:
        group = [q for q in rows if q['independent']==independent]
        sel = np.asarray([q['classes']>1 for q in group])
        a = out['codebook' if independent else 'order'] = {
            'worlds':len(group), 'nonconstant':int(sel.sum()), 'cpu_seconds': {
                arm:round(sum(q['cpu_s'][arm] for q in group),3) for arm in ARMS}}
        for n in PREFIXES:
            m = np.asarray([[q['loss'][str(n)][arm] for arm in ARMS] for q in group])
            a[str(n)] = {'loss':means(m), 'nonconstant_loss':means(m[sel]),
                    'address_gain':{x:paired(m[:,i]-m[:,3]) for i,x in enumerate(ARMS) if i != 3}}
    assert len(data)==128 and {(q['stream'],q['seed']) for q in data} == {
        (i,318652+i*1000+500+j) for i in range(4) for j in range(32)}
    data.sort(key=lambda r: (r['stream'],r['seed']))
    out['transfer_cpu_s'] = round(sum(max(q['cumulative_cpu'] for q in data if q['stream']==s)
                                         for s in range(4)),3)
    for f in ['order','codebook']:
        a = out[f+'_transfer'] = {}
        for n in ('8','32'):
            keys = ['0','4','16','64','scrambled']
            m = np.asarray([[q['losses'][f][n][t] for t in keys] for q in data])
            gain = (m[:,0]-m[:,3]).reshape(4,32).mean(1)
            scramble = (m[:,4]-m[:,3]).reshape(4,32).mean(1)
            a[str(n)] = {'loss':dict(zip(keys,m.mean(0).round(5).tolist())),
                    'gain_by_stream':gain.round(5).tolist(),
                    'gain_vs_zero':paired(gain, 3.18245),
                    'gain_vs_scrambled':paired(scramble, 3.18245)}
    if verify:
        if json.loads((root/'summary.json').read_text()) != out:
            raise ValueError('TSV mismatch')
        print("All paired summaries match")
    else:
        compact(root,rows,data)
        (root/'summary.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__ == '__main__':
    main(verify="--verify" in sys.argv)
