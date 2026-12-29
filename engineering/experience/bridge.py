"""Evaluation on a dimension-eight slice of the previous math challenge."""

from pathlib import Path
import sys, time, json
import torch
import numpy as np
from train import load

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "finding_a"))
import calibrate


def challenge(seed, b=128):
    torch.set_num_threads(1)
    net, _ = load("/tmp/exp-practice", "full", seed, 2048)
    start = time.process_time()
    fits = {
        kind: next(calibrate.train(4170 + seed, kind, (8192,)))[1] for kind in ["related", "broad"]
    }
    out = {}
    for family in ("switch", "wave"):
        worlds = []
        i = 0
        while len(worlds) < b:
            x, y = calibrate.sci.world(936000000 + seed * 20000 + i, family)
            if x.shape[1] == 8:
                worlds.append((x, y))
            i += 1
        X, Y = map(np.stack, zip(*worlds))
        raw = torch.Tensor(X) / np.sqrt(3)
        out[family] = {}
        for k in (1, 2, 4, 8, 16, 32):
            record = {}
            for x, y in worlds:
                for name, val in calibrate.apply(fits, np.vstack([x[:k], x[-16:]]), y[:k]).items():
                    record.setdefault(name, []).append(((val - y[-16:]) ** 2).mean())
            with torch.no_grad():
                # Same recipient labels. Unrelated old data available only to
                # the recurrent learner, from another instance of the same law.
                obs = torch.Tensor(Y)
                pred = net(
                    raw.roll(1, 0)[:, 32:48],
                    obs.roll(1, 0)[:, 32:48],
                    raw[:, :k],
                    obs[:, :k],
                    raw[:, -16:],
                )
                record["neural"] = (pred["mu"] - obs[:, -16:]).square().mean(1).numpy()
            out[family][k] = {m: float(np.mean(v)) for m, v in record.items()}
    out["cpu"] = time.process_time() - start
    return out


if __name__ == "__main__":
    s = int(sys.argv[1])
    data = challenge(s)
    print(data["wave"][32])
    Path(f"/tmp/bridge-{s}.json").write_text(json.dumps(data, separators=(",", ":")))
