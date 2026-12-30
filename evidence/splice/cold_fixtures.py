"""Small synthetic timing fixtures. No external measurements or candidate labels."""
from hashlib import sha256
import json
from random import Random
from time import process_time_ns

if __package__:
    from . import cold
else:
    import cold


def run():
    cold.prepare()
    records = []
    for seed in ("cold-preliminary","terminal-only-stress"):
        rng = Random(seed)
        sizes = [3]*4+[4]*4 if seed=="cold-preliminary" else [4]*2
        for i,n in enumerate(sizes):
            board = [[rng.randrange(n) for _ in range(n)] for _ in range(n)]
            words = [[rng.randrange(n) for _ in range(
                rng.randint(1,12) if seed=="cold-preliminary" else 12)] for _ in range(48)]
            def outcome(word):
                state = 0
                for event in word:
                    state = board[state][event]
                return state
            rows = [[w,outcome(w)] for w in words[:32]]
            goals = words[32:]
            upper = n**(n*n)
            for m in (16,32):
                t = process_time_ns()
                out = cold.solve(n,n,rows[:m],goals)
                elapsed = process_time_ns()-t
                if out["complete"]:
                    if not 0 < out["count"] <= upper:
                        raise ValueError("contradicted generated evidence")
                    for word,hist in zip(goals,out["forecasts"],strict=True):
                        if not hist[outcome(word)]:
                            raise ValueError("true response absent")
                    upper = out["count"]
                payload = json.dumps(out,sort_keys=True,separators=(",",":")).encode()
                s = out["stats"]
                records.append(dict(seed=seed, table=i, size=n, labels=m,
                    complete=out["complete"], count=out["count"], cpu_ns=elapsed,
                    observations=s["observation_nodes"], forecasts=s["forecast_nodes"],
                    leaves=s["leaves"], forced=s["forced"], rejected=s["rejected"],
                    events=s["events"]+s["trial_events"], sha256=sha256(payload).hexdigest()))
    return records


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2, allow_nan=False))
