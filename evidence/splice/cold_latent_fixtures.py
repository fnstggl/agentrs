"""Small independent method fixtures for the binary readout search."""
from hashlib import sha256
import json
from random import Random
import sys
from time import process_time_ns

if __package__:
    from . import cold_latent
else:
    import cold_latent


def run(limit=2_000_000):
    cold_latent.prepare()
    rng = Random("latent-observations-synthetic")
    records = []
    for n in (3,4):
        for trial in range(4):
            transition = [[rng.randrange(n) for _ in range(3)] for _ in range(n)]
            decoder = [rng.randrange(2) for _ in range(n)] if trial<3 else [0]*n

            def observe(q):
                state = 0
                for e in q:
                    state = transition[state][e]
                return decoder[state]

            words = [[rng.randrange(3) for _ in range(rng.randint(1,12))] for _ in range(48)]
            pairs = [(q,observe(q)) for q in words[:32]]
            checks = words[32:]
            bound = n**(3*n)*2**n
            for size in (16,32):
                begin = process_time_ns()
                row = cold_latent.solve(n,3,pairs[:size],checks,limit=limit)
                elapsed = process_time_ns()-begin
                if row["complete"]:
                    if not 0 < row["count"] <= bound:
                        raise ValueError("inconsistent prior counts")
                    for q,hist in zip(checks,row["forecasts"],strict=True):
                        if hist[observe(q)] == 0:
                            raise ValueError("missed known compatible program")
                    bound = row["count"]
                info = row.pop("stats")
                values = json.dumps(row,sort_keys=True,separators=(",",":")).encode()
                selected = ("observation_nodes","forecast_nodes","leaves","forecast_terms",
                            "events","trial_events","projected_words","shared_extensions")
                records.append(dict(states=n,trial=trial,rows=size,
                    classes=len({y for q,y in pairs[:size]}),limit=limit,cpu_ns=elapsed,
                    complete=row["complete"],count=row["count"],
                    semantic_sha256=sha256(values).hexdigest(),
                    **{k:info[k] for k in selected if k in info}))
    return records


if __name__ == "__main__":
    print(json.dumps(run(int(sys.argv[1]) if len(sys.argv)>1 else 2_000_000),
                     sort_keys=True,indent=2,allow_nan=False))
