"""Add the worked-example bank to a stream snapshot: the stream's own verified (model-written) programs for its first
n tasks, with one demonstration pair and the structural vector (what the agent would have stored online)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfer"))
import common  # noqa
import data as D
from swm2.cl.features import struct_vec

def bank(streams, n):
    out = []
    for s in streams:
        rows = [json.loads(l) for l in (Path("/home/user/carc/ca") / s / "full.jsonl").read_text().splitlines()][:n]
        key2tid = {D.key(t): t for t in D.SPLIT["tasks"]}
        for r in rows:
            rec = r["rec"]
            if rec.get("verified") and rec.get("path") == "llm" and rec.get("program"):
                pairs = D.load(key2tid[rec["key"]])["train"]
                out.append({"key": rec["key"], "demo": pairs[0], "program": rec["program"], "vec": struct_vec(pairs)})
    return out

if __name__ == "__main__":
    snap, outp, n, streams = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(",")
    st = json.loads(Path(snap).read_text()) if snap != "empty" else {}
    st["bank"] = bank(streams, n)
    Path(outp).write_text(json.dumps(st))
    print(outp, "bank", len(st["bank"]))
