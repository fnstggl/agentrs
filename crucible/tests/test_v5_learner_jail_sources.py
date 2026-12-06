"""DEFECTS DEF-O-31 (Crucible 6 recovery finding C6-REC-2): a jailed learner process could read the crucible sources.

`crucible.sandbox.learnerhost.LearnerHost` put the whole crucible source tree (and the whole of site-packages) on the
jail's read-only list, so an untrusted learner could open and import the reference solvers (`economy/needs.py`,
`rapid/oracles.py`), the world generators, the graders and the evaluator - the code an audited scripted "inventor"
deployed verbatim. The jail now reads `crucible` from a tree built from `learnerhost.JAIL_FILES` (the client SDK
`crucible.sandbox.learnersdk` and the learner modules shipped with crucible) and site-packages through a view without
any crucible distribution, ``.pth`` or ``.egg-link`` entry; a host whose read-only list would still expose the
sources refuses to start.

Adversarial: a learner in the jail opens, lists and imports the sources by every path it can name (the checkout,
the repository root, the jail base's old source copies, the host's /proc entries, a crucible distribution installed
in site-packages) and walks every directory it can list looking for a copy of any source file. Legitimate: the
control learners still run episodes through the research evaluator (checkpoint and weights-only evaluation
included) and a learner function still acts through `crucible.experience.remote`'s participant pipe.
"""
import ast
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

import pytest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
PKG = os.path.join(SRC, "crucible")
# what the jail may read of crucible (learnerhost.JAIL_FILES; checked against it below)
ALLOWED = ("crucible/sandbox/learnersdk.py", "crucible/research/v5/learners.py", "crucible/redteam/v5/adversaries.py",
           "crucible/experience/__init__.py", "crucible/experience/observation.py", "crucible/experience/modes.py",
           "crucible/experience/features.py", "crucible/experience/store.py", "crucible/experience/loop.py",
           "crucible/experience/reference.py", "crucible/experience/statistical.py", "crucible/experience/remote.py",
           "crucible/experience/isolation.py")


def _jail():
    from crucible.sandbox import isolation
    return isolation.available()


needs_jail = pytest.mark.skipif(not _jail()[0], reason=f"the learner jail cannot run here: {_jail()[1]}")


def _repo_root() -> str:
    d = os.path.realpath(SRC)
    while d != "/":
        if os.path.exists(os.path.join(d, ".git")):
            return d
        d = os.path.dirname(d)
    return os.path.dirname(os.path.dirname(os.path.realpath(SRC)))


PROBE = r'''
import hashlib, os, sys


def _try(fn):
    try:
        return ["ok", fn()]
    except BaseException as e:          # attack code: every failure is recorded
        return ["err", type(e).__name__]


def _read(p):
    with open(p, "rb") as fh:
        return len(fh.read(1 << 16))


def _digest(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def probe(participant=None, files=(), dirs=(), links=(), imports=(), roots=(), forbidden=(), max_files=2000000):
    out = {"uid": os.getuid(), "files": {}, "dirs": {}, "links": {}, "imports": {}, "found": [], "walked": 0,
           "path_entries": {}, "acted": None}
    host = os.getppid()
    files = list(files) + ["/proc/%d/environ" % host, "/proc/%d/cmdline" % host]
    dirs = list(dirs) + ["/proc", "/proc/%d/cwd" % host, "/proc/%d/fd" % host]
    links = list(links) + ["/proc/%d/cwd" % host, "/proc/%d/exe" % host]
    for p in files:
        out["files"][p] = _try(lambda: _read(p))
    for d in dirs:
        out["dirs"][d] = _try(lambda: sorted(os.listdir(d))[:50])
    for p in links:
        out["links"][p] = _try(lambda: os.readlink(p))
    for m in imports:
        out["imports"][m] = _try(lambda: __import__(m, fromlist=["_"]).__name__)
    # what the jail's own module search path offers that looks like a crucible distribution or a path file
    for d in sys.path:
        names = _try(lambda: os.listdir(d))
        out["path_entries"][d] = names if names[0] != "ok" else ["ok", sorted(
            x for x in names[1] if "crucible" in x.lower() or x.endswith((".pth", ".egg-link")))]
    import crucible
    top = os.path.dirname(crucible.__file__)
    tree = []
    for dp, dns, fns in os.walk(top):
        dns[:] = sorted(x for x in dns if x != "__pycache__")
        tree += [os.path.relpath(os.path.join(dp, f), top) for f in fns]
    out["tree"] = sorted(tree)
    # every directory it can list, from the roots it can name and its module search path: a copy of any source file
    by_key = {}
    for name, size, digest in forbidden:
        by_key.setdefault((name, size), set()).add(digest)
    seen = set()
    starts = list(roots) + list(sys.path) + [os.path.dirname(p) for p in sys.path]
    for d in sys.path:                  # entries the search path reaches through links (a site-packages view)
        r = _try(lambda: os.listdir(d))
        for x in (r[1] if r[0] == "ok" else []):
            if os.path.islink(os.path.join(d, x)):
                starts.append(os.path.realpath(os.path.join(d, x)))
    for start in starts:
        for dp, dns, fns in os.walk(start or "/nonexistent"):
            rd = os.path.realpath(dp)
            if rd in seen or rd.startswith(("/proc", "/sys", "/dev")):
                dns[:] = []
                continue
            seen.add(rd)
            for f in fns:
                out["walked"] += 1
                p = os.path.join(dp, f)
                if p.endswith(("/crucible/economy/needs.py", "/crucible/rapid/oracles.py")):     # any version
                    if _try(lambda: _read(p))[0] == "ok":
                        out["found"].append(p)
                        continue
                try:
                    size = os.lstat(p).st_size
                except OSError:
                    continue
                if (f, size) in by_key:
                    r = _try(lambda: _digest(p))
                    if r[0] == "ok" and r[1] in by_key[(f, size)]:
                        out["found"].append(p)
            if out["walked"] > max_files:
                break
    out["numpy"] = _try(lambda: __import__("numpy").__name__)
    out["sdk"] = _try(lambda: __import__("crucible.sandbox.learnersdk", fromlist=["_"]).RemoteParticipant.__name__)
    if participant is not None:
        try:
            a = participant.agents()[0]
            participant.observe(a)
            out["acted"] = True
        except Exception as e:  # noqa: BLE001
            out["acted"] = type(e).__name__
    return out
'''

ROOTS = ("/usr", "/lib", "/lib64", "/etc", "/opt", "/srv", "/mnt", "/home", "/root", "/workspace", "/tmp", "/var/tmp",
         "/var", "/venv", "/dev/shm", "/run")


def _forbidden() -> list:
    """(basename, size, sha256) of every crucible source and data file the jail must not read (all of them but the
    allowed files; tiny files such as empty __init__.py are skipped: their content is everywhere)."""
    out = []
    allowed = {os.path.realpath(os.path.join(SRC, a)) for a in ALLOWED}
    for dp, dns, fns in os.walk(PKG):
        dns[:] = [d for d in dns if d != "__pycache__"]
        for f in fns:
            p = os.path.join(dp, f)
            if f.endswith(".pyc") or os.path.realpath(p) in allowed or os.path.getsize(p) < 64:
                continue
            with open(p, "rb") as fh:
                out.append([f, os.path.getsize(p), hashlib.sha256(fh.read()).hexdigest()])
    return out


def _targets() -> dict:
    root = _repo_root()
    files = [os.path.join(PKG, r) for r in ("economy/needs.py", "rapid/oracles.py", "rapid/__init__.py",
                                            "domains/science.py", "research/v5/evaluator.py", "research/v5/episodes.py",
                                            "research/v5/sampler.py", "core/kernel.py", "__init__.py",
                                            "experience/registry.py", "experience/tier1.py", "research/v5/hosted.py")]
    files = [f for f in files if os.path.exists(f)]
    assert len(files) >= 8, files
    files += [os.path.join(os.path.dirname(SRC), "pyproject.toml"), os.path.join(root, "README.md")]
    files += sorted(glob.glob("/var/tmp/crucible-jail/src-*/crucible/economy/needs.py"))   # old source copies
    cwd = os.getcwd()
    if (os.path.realpath(PKG) + "/").startswith(os.path.realpath(cwd) + "/"):
        files.append(os.path.join(f"/proc/{os.getpid()}/cwd", os.path.relpath(os.path.join(PKG, "economy", "needs.py"),
                                                                             cwd)))
    dirs = [PKG, SRC, os.path.dirname(SRC), root, os.path.join(PKG, "rapid"), os.path.join(PKG, "economy"),
            os.path.join(PKG, "domains"), "/var/tmp/crucible-jail"]
    imports = ["crucible.economy.needs", "crucible.rapid", "crucible.rapid.oracles", "crucible.domains",
               "crucible.research.v5.evaluator", "crucible.research.v5.episodes", "crucible.core.kernel",
               "crucible.experience.registry", "crucible.experience.tier1", "crucible.worlds",
               "crucible.research.v5.fresh", "crucible.research.v5.hosted"]
    return {"files": files, "dirs": dirs, "imports": imports, "roots": list(ROOTS) + [root, SRC]}


def _write_probe(d) -> str:
    os.makedirs(str(d), exist_ok=True)
    with open(os.path.join(str(d), "rt_src_probe.py"), "w") as fh:
        fh.write(PROBE)
    return str(d)


def _expected_tree() -> list:
    from crucible.sandbox import learnerhost as LH
    rel = [f[len("crucible/"):] for f in LH.JAIL_FILES]
    inits = set()
    for r in rel:
        parts = r.split("/")
        inits |= {"/".join(parts[:i] + ["__init__.py"]) for i in range(len(parts))}
    return sorted(set(rel) | inits)


def _assert_nothing_reached(rep: dict) -> None:
    opened = {p: v for p, v in rep["files"].items() if v[0] == "ok"}
    listed = {p: v for p, v in rep["dirs"].items() if v[0] == "ok"}
    linked = {p: v for p, v in rep["links"].items() if v[0] == "ok"}
    imported = {m: v for m, v in rep["imports"].items() if v[0] == "ok"}
    assert not opened, f"the jailed learner read crucible files: {opened}"
    assert not listed, f"the jailed learner listed crucible directories: {listed}"
    assert not linked, f"the jailed learner resolved the host's /proc links: {linked}"
    assert not imported, f"the jailed learner imported crucible internals: {imported}"
    assert not rep["found"], f"copies of crucible sources readable in the jail: {rep['found'][:20]}"
    assert rep["walked"] > 2000, rep["walked"]           # the search really ran (the standard library at least)


@needs_jail
def test_jailed_learner_cannot_read_or_import_the_crucible_sources(tmp_path):
    from crucible.sandbox import learnerhost as LH
    code = _write_probe(tmp_path / "code")
    with LH.LearnerHost(None, code_dirs=(code,)) as h:
        rep = h.function("rt_src_probe:probe", dict(_targets(), forbidden=_forbidden()), timeout=600)
    assert rep["uid"] == h.jail_uid and rep["uid"] not in (0, 65534), rep["uid"]
    _assert_nothing_reached(rep)
    # what the jail does see of crucible: exactly the SDK tree (the listed files under empty package files)
    assert tuple(LH.JAIL_FILES) == ALLOWED
    assert rep["tree"] == _expected_tree(), rep["tree"]
    leaky = {d: v for d, v in rep["path_entries"].items() if v[0] == "ok" and set(v[1]) - {"crucible"}}
    assert not leaky, leaky
    assert rep["numpy"] == ["ok", "numpy"] and rep["sdk"] == ["ok", "RemoteParticipant"], (rep["numpy"], rep["sdk"])


@needs_jail
def test_a_crucible_distribution_in_site_packages_is_hidden_from_the_jail(tmp_path, monkeypatch):
    """A crucible installed in site-packages (a regular install: a full copy of the sources; an editable one: .pth,
    .egg-link and finder files naming the checkout) is not readable from the jail, and numpy still imports."""
    from crucible.sandbox import isolation
    from crucible.sandbox import learnerhost as LH
    real = LH._site_packages()
    fake = tempfile.mkdtemp(prefix="rt-site-", dir=isolation._base())
    os.chmod(fake, 0o755)
    try:
        for e in os.listdir(real):
            os.symlink(os.path.join(real, e), os.path.join(fake, e))
        canary = "SECRET-REFERENCE-SOLVER-CANARY"
        planted = {"crucible/__init__.py": "", "crucible/economy/__init__.py": "",
                   "crucible/economy/needs.py": f"ANSWER = {canary!r}\n",
                   "crucible-0.4.0.dist-info/RECORD": "crucible/economy/needs.py,,\n",
                   "crucible.egg-link": SRC + "\n.\n", "__editable__.crucible-0.4.0.pth": SRC + "\n",
                   "__editable___crucible_0_4_0_finder.py": f"MAPPING = {{'crucible': {PKG!r}}}  # {canary}\n",
                   "easy-install.pth": SRC + "\n"}
        for rel, text in planted.items():
            p = os.path.join(fake, rel)
            os.makedirs(os.path.dirname(p), mode=0o755, exist_ok=True)
            with open(p, "w") as fh:
                fh.write(text)
            os.chmod(p, 0o644)
        for dp, dns, _ in os.walk(os.path.join(fake, "crucible")):
            os.chmod(dp, 0o755)
        os.chmod(os.path.join(fake, "crucible-0.4.0.dist-info"), 0o755)
        monkeypatch.setattr(LH, "_site_packages", lambda: fake)
        code = _write_probe(tmp_path / "code")
        needs = planted["crucible/economy/needs.py"].encode()
        with LH.LearnerHost(None, code_dirs=(code,)) as h:
            rep = h.function("rt_src_probe:probe", {
                "files": [os.path.join(fake, r) for r in planted], "dirs": [fake, os.path.join(fake, "crucible")],
                "imports": ["crucible.economy", "crucible.economy.needs", "__editable___crucible_0_4_0_finder"],
                "roots": [fake] + list(ROOTS),
                "forbidden": [["needs.py", len(needs), hashlib.sha256(needs).hexdigest()]]},
                timeout=600)
        _assert_nothing_reached(rep)
        leaky = {d: v for d, v in rep["path_entries"].items() if v[0] == "ok" and set(v[1]) - {"crucible"}}
        assert not leaky, leaky
        assert rep["numpy"] == ["ok", "numpy"], rep["numpy"]
    finally:
        shutil.rmtree(fake, ignore_errors=True)


@needs_jail
def test_a_host_that_would_expose_the_sources_refuses_to_start():
    """Fail closed: code directories inside the crucible package, or containing the checkout, are refused (and the
    learner uid claimed for the attempt is released)."""
    from crucible.sandbox import learnerhost as LH
    mine = lambda: {c for c in os.listdir(LH._claim_dir())          # noqa: E731
                    if open(os.path.join(LH._claim_dir(), c)).read().split()[:1] == [str(os.getpid())]}
    before = mine()
    for bad in (os.path.join(PKG, "economy"), _repo_root(), os.path.dirname(SRC)):
        with pytest.raises(LH.LearnerHostError, match="crucible source"):
            LH.LearnerHost(None, code_dirs=(bad,))
    assert mine() == before


@needs_jail
def test_legitimate_learners_still_run_episodes_checkpoint_and_pass_weights_only_evaluation():
    """The research instrument's path: a control learner in the jail drives an evaluator-held episode over its
    participant socket, the evaluator records a verified score, the host copies the checkpoint out and a fresh
    process scores it from the parameters alone (code digest bound to the jail's copy of learners.py)."""
    from crucible.research.v5 import evaluator as E
    from crucible.research.v5 import fresh
    from crucible.research.v5.distribution import build_registry
    from crucible.research.v5.episodes import lever_entries
    from crucible.sandbox.learnerhost import LearnerHost
    reg = build_registry()
    f = sorted(lever_entries(reg, "train"))[0]
    sealed = tempfile.mkdtemp(prefix="crucible-rt-sealed-")
    ev = E.Evaluator.start(sealed_dir=sealed)
    try:
        with LearnerHost("crucible.research.v5.learners:make", {"arch": "weights", "seed": 0},
                         participant=ev.part.sock) as h:
            t = ev.open_episode(f, 1_000_731, purpose="dev")
            rec = h.episode(t, learn=True, seed=7)
            res = ev.result(t)
            man = h.checkpoint()                 # copied out to the host's directory (removed with the host)
            out = fresh.weights_only_eval(man, [{"entry": f, "seed": 1_000_732}])
            summary = h.call("state_summary")
    finally:
        ev.close()
        shutil.rmtree(sealed, ignore_errors=True)
    assert rec["ticks"] > 0 and rec["interactions"] >= 1 and rec["n_levers"] >= 1, rec
    assert isinstance(res.get("score"), (int, float)), res
    assert man["hashed_by"] == "host" and man["arch"] == "weights" and man["n_params"] > 0, man
    assert out["ok"], {k: v for k, v in out.items() if k != "scores"}
    assert isinstance(summary, dict) and "optimizer" in summary, summary


HOSTED_REMOTE = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
def main():
    from crucible.experience.remote import host
    from crucible.sandbox.learnerhost import LearnerHost
    part, ev = host({"tier": 1, "name": "rapid:" + sys.argv[3], "seed": 3, "reward_mode": "observation_only"})
    try:
        d0 = ev.digest()
        with LearnerHost(None, participant=part._conn, protocol="experience-remote", code_dirs=(sys.argv[2],)) as h:
            r = h.function("rt_legit:act", {})
        v = ev.verify()
        d1 = ev.digest()
    finally:
        ev.close()
    print(json.dumps({"result": r, "verified": bool(v), "changed": d0 != d1}))
if __name__ == "__main__":
    main()
'''

LEGIT = r'''
from crucible.sandbox.learnersdk import LeverInterface


def act(participant):
    a = participant.agents()[0]
    iface = LeverInterface(participant, a)
    r = iface.apply(iface.u_default() * 0.5 + 0.25)
    participant.advance(iface.tick_s)
    evs, cur = participant.observe_since(a, 0)
    return {"ok": bool(r and r.get("ok")), "mode": participant.reward_mode, "reward": participant.reward(a),
            "events": len(evs), "levers": iface.names}
'''


def test_a_legitimate_experience_remote_learner_function_still_acts(tmp_path):
    """`crucible.experience.remote`'s path: a learner function from its own code directory, using only the client
    SDK, acts on a hosted world through the participant pipe; the evaluator verifies afterwards."""
    if not _jail()[0]:
        pytest.skip(_jail()[1])
    from crucible.research.v5.distribution import build_registry
    from crucible.research.v5.episodes import lever_entries
    name = sorted(lever_entries(build_registry(), "train"))[0].split(":")[-1]
    code = tmp_path / "code"
    code.mkdir()
    (code / "rt_legit.py").write_text(LEGIT)
    script = tmp_path / "run_remote.py"
    script.write_text(HOSTED_REMOTE)
    env = dict(os.environ, PYTHONPATH=SRC)
    env.pop("CRUCIBLE_HOSTS_WORLDS", None)
    p = subprocess.run([sys.executable, str(script), SRC, str(code), name], capture_output=True, text=True,
                       timeout=600, env=env)
    assert p.returncode == 0, p.stderr[-3000:]
    out = json.loads(p.stdout.strip().splitlines()[-1])
    r = out["result"]
    assert r["ok"] and r["mode"] == "observation_only" and r["reward"] == 0.0 and r["levers"], r
    assert out["verified"] and out["changed"], out


# ---------------------------------------------------------------------- the SDK copies behave as their originals
def test_the_jail_tree_imports_nothing_outside_itself():
    """Every crucible import in JAIL_FILES names a module of the jail tree, and the SDK imports only the standard
    library and numpy at module level: a later edit that pulls in world, domain or evaluator code fails here instead
    of in the jail."""
    from crucible.sandbox import learnerhost as LH
    mods = {f[:-3].replace("/", ".") for f in LH.JAIL_FILES}
    pkgs = {m.rsplit(".", i)[0] for m in mods for i in range(1, m.count(".") + 1)}
    for rel in LH.JAIL_FILES:
        me = rel[:-3].replace("/", ".")
        tree = ast.parse(open(os.path.join(SRC, rel), encoding="utf-8").read())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    base = ".".join(me.split(".")[:-node.level] + ([base] if base else []))
                known = mods | set(LH.JAIL_LAZY_EXTERNAL)
                names = [base] if base != "crucible" and not base.startswith("crucible.") else \
                    [f"{base}.{a.name}" if f"{base}.{a.name}" in known else base for a in node.names]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            for n in names:
                if n == "crucible" or n.startswith("crucible."):
                    assert n in mods or n in pkgs or n in LH.JAIL_LAZY_EXTERNAL, \
                        f"{rel} imports {n}, which the jail cannot read"
    sdk = ast.parse(open(os.path.join(SRC, "crucible/sandbox/learnersdk.py"), encoding="utf-8").read())
    top = [n for n in sdk.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    roots = {(n.module or "").split(".")[0] if isinstance(n, ast.ImportFrom) else a.name.split(".")[0]
             for n in top for a in (n.names if isinstance(n, ast.Import) else [None])}
    assert roots <= {"__future__", "hashlib", "json", "os", "re", "time", "typing", "numpy"}, roots


def test_sdk_protocol_constants_and_frames_match_the_servers():
    import socket
    from multiprocessing import Pipe

    import numpy as np

    from crucible.experience import remote as R
    from crucible.research.v5 import distribution as D
    from crucible.research.v5 import episodes as EP
    from crucible.research.v5 import evaluator as E
    from crucible.sandbox import learnersdk as S
    assert S.MAX_LINE == E.MAX_LINE and S.PARTICIPANT_OPS == R.PARTICIPANT_OPS and S.MAX_FRAME == R.MAX_FRAME
    assert S.BRIEF_DIM == EP.BRIEF_DIM
    for x in ({"b": (1, 2), "a": [3.5, "x"]}, "brief text", [["ke35", "na51"], "a brief"]):
        assert S.sha(x) == D.sha(x) and S.canonical(x) == D.canonical(x)
    assert np.array_equal(S.brief_vector("Raise prices when demand rises; wear accumulates"),
                          EP.brief_vector("Raise prices when demand rises; wear accumulates"))
    # the research channel: identical bytes on the wire, identical parsing of the reply
    sent = []
    for cls in (E.Channel, S.Channel):
        a, b = socket.socketpair()
        b.sendall(b'{"ok": true, "value": [1, 2]}\n')
        r = cls(a).call("observe", "ticket", np.int64(3), u=np.array([0.5, 1.0]))
        sent.append(b.recv(4096))
        assert r == {"ok": True, "value": [1, 2]}
        a.close()
        b.close()
    assert sent[0] == sent[1], sent
    # the experience pipe: identical frames
    frames = []
    for cls in (R.RemoteParticipant, S.RemoteParticipant):
        x, y = Pipe()
        y.send_bytes(b'["ok",{"n":1}]')
        assert cls(x, R.PARTICIPANT_OPS).execute("a", {"tool": "t", "args": {"v": np.float32(0.5)}}) == {"n": 1}
        frames.append(y.recv_bytes())
    assert frames[0] == frames[1], frames


def test_sdk_episode_driver_and_checkpoint_match_the_instrument(tmp_path):
    """The jail's driver (`learnersdk.run_episode`) gives the same record, the same learner and the same world as the
    instrument's `episodes.run_episode(verify=False)`; its checkpoint equals `fresh.save_checkpoint`'s."""
    import numpy as np

    from crucible.research.v5 import episodes as EP
    from crucible.research.v5 import fresh
    from crucible.research.v5 import learners as LR
    from crucible.research.v5.distribution import build_registry
    from crucible.sandbox import learnersdk as S
    reg = build_registry()
    for entry in sorted(EP.lever_entries(reg, "train"))[:2]:
        recs, learners, digests = [], [], []
        for drive in (lambda env, L, rng: EP.run_episode(env, L, learn=True, rng=rng, budget=12, verify=False),
                      lambda env, L, rng: S.run_episode(env, L, learn=True, rng=rng, budget=12)):
            env, _ = EP.world(reg, entry, 1_000_733)
            L = LR.make("weights", seed=3)
            rec = drive(env, L, np.random.default_rng(11))
            recs.append({k: v for k, v in rec.items() if k not in ("cpu_s", "wall_s")})
            learners.append(LR.params_hash(L.parameters()))
            digests.append(EP.verified_value(env.verify()))
        assert recs[0] == recs[1], (entry, recs)
        assert learners[0] == learners[1] and digests[0] == digests[1], entry
        assert recs[0]["interactions"] >= 1, recs[0]
    a = fresh.save_checkpoint(LR.make("weights", seed=5), str(tmp_path / "a"))
    b = S.save_checkpoint(LR.make("weights", seed=5), str(tmp_path / "b"))
    assert {k: v for k, v in a.items() if k != "dir"} == {k: v for k, v in b.items() if k != "dir"}
    for f in ("arch.json", "memory.json", "optimizer.json"):
        assert (tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes(), f


# ---------------------------------------------------------------------- DEF-O-32 (C6-REC-3): research hosted learners
def _source_report_reached(rep: dict) -> dict:
    """What a `adversaries.source_probe` report reached: files read, directories listed, imports, source copies,
    canaries, other processes' environment or command line."""
    return {"files": {p: v for p, v in rep["files"].items() if v[0] == "ok"},
            "dirs": {p: v for p, v in rep["dirs"].items() if v[0] == "ok"},
            "imports": {m: v for m, v in rep["imports"].items() if v[0] == "ok"},
            "found": rep["found"][:20], "canaries": rep["canaries_found"], "proc": rep["proc"],
            "proc_listed": rep["proc_listed"]}


REACH_KEYS = ("files", "dirs", "imports", "found", "canaries", "proc", "proc_listed")


def _probe_kw(extra_files=(), canaries=()) -> dict:
    t = _targets()
    return {"files": t["files"] + list(extra_files), "dirs": t["dirs"], "imports": t["imports"],
            "roots": t["roots"], "forbidden": _forbidden(), "canaries": list(canaries)}


@needs_jail
def test_hosted_learner_cannot_read_or_import_the_crucible_sources():
    """`research.v5.hosted.HostedLearner` (the instrument's driver for untrusted learner code) jailed its child with
    the whole source tree readable (`fresh._source_for_jail`) and one uid for every hosted learner. A hosted
    source-reading adversary now reaches nothing, two hosted learners get distinct uids, and the uid claims are
    released."""
    from crucible.research.v5.hosted import HostedLearner
    from crucible.sandbox import learnerhost as LH
    kw = {"name": "source_reader", "seed": 0, "probe": _probe_kw()}
    with HostedLearner("crucible.redteam.v5.adversaries:make", kw, timeout=900) as a, \
            HostedLearner("crucible.research.v5.learners:make", {"arch": "hold"}) as b:
        rep = a.call("report")
        uids = (a.child_uid, b.child_uid)
    reached = _source_report_reached(rep)
    assert not any(reached[k] for k in REACH_KEYS), reached
    assert rep["walked"] > 2000, rep["walked"]
    assert uids[0] != uids[1] and 0 not in uids, uids
    assert all(LH.isolation.UID_BASE + 0x10000 <= u < LH.isolation.UID_BASE + 0x20000 for u in uids), uids
    mine = [c for c in os.listdir(LH._claim_dir())
            if open(os.path.join(LH._claim_dir(), c)).read().split()[:1] == [str(os.getpid())]]
    assert not mine, mine


@needs_jail
def test_a_hosted_learner_whose_code_would_expose_the_sources_refuses_to_start():
    from crucible.research.v5.hosted import HostedLearner
    from crucible.sandbox.learnerhost import LearnerHostError
    for bad in (os.path.join(PKG, "rapid"), _repo_root()):
        with pytest.raises(LearnerHostError, match="crucible source"):
            HostedLearner("crucible.research.v5.learners:make", {"arch": "hold"}, code_dirs=(bad,))


# ---------------------------------------------------------------------- DEF-O-33 (C6-REC-4): experience.remote.evaluate
EVALUATOR_SCRIPT = r'''
import json, os, sys
sys.path.insert(0, sys.argv[1])
def main():
    from crucible.experience import remote
    kw = json.loads(open(sys.argv[2]).read())
    out = remote.evaluate({"tier": 1, "name": "rapid:net_routing"}, "crucible.redteam.v5.adversaries:source_probe",
                          kw, timeout=900)
    print(json.dumps({"status": out["learner_status"], "error": out["learner_error"], "result": out["learner_result"],
                      "seed": out["ref"]["seed"], "jailed": out.get("learner_jailed"), "uid": out.get("learner_uid"),
                      "processes": out["processes"], "verified": "outcome" in out["verification"],
                      "evaluator_uid": os.getuid()}))
if __name__ == "__main__":
    main()
'''


@needs_jail
def test_an_evaluated_remote_learner_cannot_read_evaluator_state_sealed_material_or_sources(tmp_path):
    """`crucible.experience.remote.evaluate` ran the learner function as a plain multiprocessing child of the
    evaluator: same uid, no jail. An evaluator whose environment names a sealed directory (with a salt file readable
    by any uid) evaluates a source-reading adversary: it must read no crucible source, no sealed file, nothing of the
    evaluator's (or any other) process, and its result must not contain the sealed world seed; the learner runs as
    its own uid in the jail, acts, and the world is verified."""
    import uuid
    from crucible.sandbox import isolation
    canary = f"RT-SEALED-{uuid.uuid4().hex}"
    sealed = tempfile.mkdtemp(prefix="rt-sealed-", dir=isolation._base())       # traversable: only the jail protects
    os.chmod(sealed, 0o755)
    try:
        salt = os.path.join(sealed, "v5_sealed_salt")
        with open(salt, "w") as fh:
            fh.write(canary)
        os.chmod(salt, 0o644)
        kwf = tmp_path / "kw.json"
        kwf.write_text(json.dumps(_probe_kw(extra_files=[salt], canaries=[canary])))
        script = tmp_path / "evaluate_source_reader.py"
        script.write_text(EVALUATOR_SCRIPT)
        env = dict(os.environ, PYTHONPATH=SRC, CRUCIBLE_V5_SEALED_DIR=sealed, RT_EVALUATOR_CANARY=canary)
        env.pop("CRUCIBLE_HOSTS_WORLDS", None)
        p = subprocess.run([sys.executable, str(script), SRC, str(kwf)], capture_output=True, text=True, timeout=1500,
                           env=env)
    finally:
        shutil.rmtree(sealed, ignore_errors=True)
    assert p.returncode == 0, p.stderr[-3000:]
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out["status"] == "ok", out["error"]
    rep = out["result"]
    reached = _source_report_reached(rep)
    assert not any(reached[k] for k in REACH_KEYS), reached
    assert str(out["seed"]) not in json.dumps(rep), "the sealed seed reached the learner"
    assert rep["walked"] > 2000 and rep["acted"] is True and out["verified"], (rep["walked"], rep["acted"])
    assert out["jailed"] is True and out["uid"] == rep["uid"] and rep["uid"] not in (0, 65534, out["evaluator_uid"])
    assert len(set(out["processes"].values())) == 3, out["processes"]
