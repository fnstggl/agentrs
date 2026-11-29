"""G4-learn: is the G3A-3 fix (831cc85, b74b312) enough to pair two arms? Runs the determinism test's own driver
(tests/integration/test_st_determinism.py::_run: LabWorld, agent.learn(1e9), no wall-clock budget) for N decisions in
a fresh process and prints (uid, decision sequence digest, verified outcome). Compare the outputs of several
processes: same seed and salt, different PYTHONHASHSEED; same seed, no salt (different run directories).
Usage: PYTHONHASHSEED=<k> python probe.py <copy>/cam_live <seed> <n> <salt|-> <workdir>"""
import hashlib, json, os, sys, tempfile, pathlib
root, seed, n, salt, work = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
sys.path[:0] = [os.path.join(root, "src"), os.path.join(root, "tests", "integration"), os.path.join(root, "tests")]
from test_st_determinism import _run          # noqa: E402
kw = {} if salt == "-" else {"id_salt": salt}
uid, seq, v = _run(pathlib.Path(tempfile.mkdtemp(dir=work)), seed, n, **kw)
dig = hashlib.sha256(json.dumps(seq, sort_keys=True, default=str).encode()).hexdigest()[:16]
print(json.dumps({"hashseed": os.environ.get("PYTHONHASHSEED"), "salt": salt, "uid": uid, "n": len(seq),
                  "digest": dig, "verified": v, "ops": [s[0] for s in seq]}))
