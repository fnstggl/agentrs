"""G5: bitwise determinism of reader predictions across processes. Re-runs the first N views of one arm in a fresh
process and compares every field except cpu_s with the gate run's predictions (written by other processes)."""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "runs", "w0")
model, arm, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
ref = os.path.join(R, f"preds_{arm}_{model}.jsonl")
out = os.path.join(R, f"g5_rerun_{arm}_{model}.jsonl")
if os.path.exists(out):
    os.remove(out)
sysf = [os.path.join(R, "manual.txt")] + ([os.path.join(R, "oracle.txt")] if arm == "oracle" else [])
subprocess.run([sys.executable, os.path.join(HERE, "demo", "reader_eval.py"), "--model", model, "--views",
                os.path.join(R, "views.jsonl"), "--system", *sysf, "--out", out, "--limit", str(n)], check=True,
               stderr=subprocess.DEVNULL)
strip = lambda d: {k: v for k, v in d.items() if k != "cpu_s"}  # noqa: E731
a = [strip(json.loads(x)) for x in open(ref)][:n]
b = [strip(json.loads(x)) for x in open(out)][:n]
same = sum(x == y for x, y in zip(a, b))
res = {"model": model, "arm": arm, "n": n, "identical_items": same, "reader_predictions_identical": same == n == len(b),
       "null_scores_identical": json.load(open(ref + ".null.json")) == json.load(open(out + ".null.json"))}
json.dump(res, open(os.path.join(R, "determinism.json"), "w"), indent=1)
print(json.dumps(res))
