"""Proof of concept (no LLM calls): skills run in an OS sandbox; every environment action they take goes
through a capability broker in the parent that holds the real AutomationBench world.

Run inside the AutomationBench venv, from the track root:
    PYTHONPATH=src /home/user/swm_ext/venvs/automationbench/bin/python \
        archaeology/raw/P2_skills/capability_broker_poc.py > archaeology/raw/P2_skills/capability_broker_poc.out.txt

Layout
  parent (this process): ABEnv for one dev task + CapabilityBroker(manifest). No skill code runs here.
  child: `unshare --user --map-root-user --net --pid --mount --uts --ipc --fork`, a fresh tmpfs root that holds
         only a read-only bind of /usr (+ /bin,/lib,/lib64,/sbin symlinks), a private /proc, an 8 MB tmpfs /tmp
         and /dev/{null,urandom,zero}; pivot_root; `env -i`; `prlimit` (address space, CPU seconds, open files,
         processes); then /usr/bin/python3.13 -I running the UNMODIFIED src/swm/skills.py SkillRuntime (its
         source text is sent over the pipe), whose act() is an RPC over stdin/stdout to the parent broker.
  The broker answers an action only if it matches a declared capability (tool name, or HTTP method + URL
  template with {} = one path segment). Undeclared actions are refused (403-style tool error) and logged.
  The manifest is derived STATICALLY from the skill's AST (constant folding of str concatenation / f-strings;
  parameters and locals become {}), which is also the grounding step a gate would check against the
  agent-visible endpoint catalogue.

Tests (all on seed-0 LEARN/dev tasks only; the skills are the six from results/ab_pilot_swm_s0):
  T1 static effect extraction for the six skills;
  T2 parity: sandboxed run vs. in-process SkillRuntime run (ok flag, action sequence, record-view end state);
  T3 enforcement: a manifest without the addTag capability -> refused, logged, no tag record written;
  T4 isolation probes inside the same sandbox (network, filesystem, environment, pid view, CPU, memory, fork);
  T5 dialect escapes through the skill runtime (dunder access, open(), infinite loop);
  T5b the P2 audit's validator-passing escape primitive (gi_frame.f_back.f_back.f_globals) run INSIDE the sandbox:
      what it can still reach (file write to the repo, API-key env vars, network, world-model modules,
      subprocess, an un-traceable infinite loop);
  T1 also grounds every extracted capability against the agent-visible endpoint catalogue (api_search schemas);
  wall times are reported in T2 (overhead per sandboxed run vs. in-process).
"""
from __future__ import annotations

import ast
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True  # never leave __pycache__ in other teams' folders (we import P2_audit/sandbox_probe)
ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from replay_gate import AD, CASES, SAME_CALL, diff, records  # noqa: E402
from swm.skills import SkillRuntime  # noqa: E402

RUN = ROOT / "results" / "ab_pilot_swm_s0"
SKILLS_PY = (ROOT / "src" / "swm" / "skills.py").read_text()
PY = "/usr/bin/python3.13"  # /usr/bin/python3 is an /etc/alternatives link, which the sandbox does not contain
SCRATCH = Path(os.environ.get("P2_SBX_TMP", "/tmp/claude-0/s/037109926040/scratchpad/sbx"))

SANDBOX_SH = r"""
set -eu
NR="$1"; shift
mount --make-rprivate /
mount -t tmpfs -o size=16m,mode=755 none "$NR"
mkdir -p "$NR/usr"; mount --bind /usr "$NR/usr"; mount -o remount,bind,ro,nosuid,nodev "$NR/usr"
for l in bin lib lib64 sbin; do
  if [ -L "/$l" ]; then ln -s "$(readlink "/$l")" "$NR/$l"; fi
done
mkdir -p "$NR/proc" "$NR/tmp" "$NR/dev" "$NR/old"
mount -t proc proc "$NR/proc"
mount -t tmpfs -o size=8m,nosuid,nodev none "$NR/tmp"
for d in null urandom zero; do touch "$NR/dev/$d"; mount --bind "/dev/$d" "$NR/dev/$d"; done
cd "$NR"; /usr/sbin/pivot_root . old; umount -l /old; rmdir /old
mount -o remount,bind,ro /
cd /
exec /usr/bin/env -i PATH=/usr/bin "$@"
"""

LIMITS = ["--as=600000000", "--cpu=5", "--nofile=32", "--nproc=1"]

RUNNER = r"""
import json, sys, types, dataclasses
rd, wr = sys.stdin, sys.stdout
init = json.loads(rd.readline())
mod = types.ModuleType("swm_skills_sandboxed")
sys.modules[mod.__name__] = mod
exec(compile(init["runtime_src"], "swm/skills.py", "exec"), mod.__dict__)
def act(name, args):
    wr.write(json.dumps({"op": "act", "name": name, "args": args}) + "\n"); wr.flush()
    rep = json.loads(rd.readline())
    return rep["ok"], rep["obs"]
rt = mod.SkillRuntime(act, init["sources"], max_actions=init.get("max_actions", 40))
run = rt.run(init["skill"], init["args"])
wr.write(json.dumps({"op": "done", "run": dataclasses.asdict(run)}, default=str) + "\n"); wr.flush()
"""


# ----------------------------------------------------------------------------- static effect extraction
def _fold(node: ast.AST, consts: dict[str, str]) -> str:
    """Fold a URL expression to a template: string literals kept, anything dynamic -> '{}'."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return consts.get(node.id, "{}")
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _fold(node.left, consts) + _fold(node.right, consts)
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) else "{}" for v in node.values)
    return "{}"


def _norm_template(url: str) -> str:
    url = url.split("?")[0].replace("https://", "").replace("http://", "")
    return re.sub(r"(\{\})+", "{}", url)


def template_regex(t: str) -> re.Pattern:
    return re.compile("".join("[^/]+" if part == "{}" else re.escape(part) for part in re.split(r"(\{\})", t)))


def extract_effects(src: str, name: str) -> dict:
    """Static effect extraction: every call('api_fetch', method=<literal>, url=<foldable expr>) -> 'METHOD template'.
    Locals assigned exactly once are folded (two passes, so `base = ...; url = base + ...` resolves)."""
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    assigns: dict[str, list[ast.AST]] = {}
    for n in ast.walk(fn):
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            assigns.setdefault(n.targets[0].id, []).append(n.value)
    consts: dict[str, str] = {}
    for _ in range(2):
        for var, vals in assigns.items():
            if len(vals) == 1 and isinstance(vals[0], (ast.Constant, ast.BinOp, ast.JoinedStr)):
                t = _fold(vals[0], consts)
                if t.replace("{}", ""):
                    consts[var] = t
    caps, unresolved, calls_other = [], [], []
    for n in ast.walk(fn):
        if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)):
            continue
        if n.func.id != "call":
            calls_other.append(n.func.id)
            continue
        if not (n.args and isinstance(n.args[0], ast.Constant)):
            unresolved.append(ast.unparse(n)[:80])
            continue
        tool = n.args[0].value
        if tool != "api_fetch":
            caps.append(tool)
            continue
        kw = {k.arg: k.value for k in n.keywords}
        m = kw.get("method")
        method = m.value.upper() if isinstance(m, ast.Constant) and isinstance(m.value, str) else None
        url = _norm_template(_fold(kw["url"], consts)) if "url" in kw else None
        if method is None or url is None or "{}" in url.split("/")[0]:
            unresolved.append(ast.unparse(n)[:80])  # dynamic method or host: cannot be granted statically
            continue
        caps.append(f"{method} {url}")
    return {"capabilities": sorted(set(caps)), "unresolved_calls": unresolved, "other_calls": sorted(set(calls_other))}


def agent_visible_catalogue() -> list[tuple[str, re.Pattern, str]]:
    """The endpoint catalogue an agent can read through api_search (schemas/*.jsonc): (method, url regex, id).
    Public documentation, not hidden state: a learner may use it for grounding."""
    from automationbench.tools.api.search import _compute_url, _load_schemas
    cat = []
    for api, sch in _load_schemas().items():
        for ep in sch.get("endpoints", []):
            url = _compute_url(api, sch.get("baseUrl", ""), ep["path"]).split("?")[0]
            url = url.replace("https://", "").replace("http://", "")
            rx = re.compile("".join("[^/]+" if part.startswith("{") else re.escape(part)
                                    for part in re.split(r"(\{[^}]*\})", url)))
            cat.append((ep["method"].upper(), rx, f"{api}:{ep.get('id', '')}"))
    return cat


def ground(capability: str, cat) -> list[str]:
    """Endpoint ids that a capability template can address (template instantiated with a dummy segment)."""
    if " " not in capability:
        return ["<tool>"]
    m, t = capability.split(" ", 1)
    probe = t.replace("{}", "x0x0")
    return [eid for cm, rx, eid in cat if cm == m and rx.fullmatch(probe)]


# ----------------------------------------------------------------------------- broker
class CapabilityBroker:
    def __init__(self, env, manifest: list[str], max_calls: int = 40) -> None:
        self.env, self.manifest, self.max_calls = env, list(manifest), max_calls
        self.log: list[dict] = []
        self.denied: list[str] = []

    @staticmethod
    def _key(name: str, args: dict) -> str:
        if name != "api_fetch":
            return name
        url = str(args.get("url", "")).split("?")[0].replace("https://", "").replace("http://", "")
        return f"{str(args.get('method', 'GET')).upper()} {url}"

    def _allowed(self, key: str) -> bool:
        for cap in self.manifest:
            if " " not in cap:
                if cap == key:
                    return True
                continue
            cm, cu = cap.split(" ", 1)
            km, ku = key.split(" ", 1) if " " in key else ("", key)
            if cm == km and template_regex(cu).fullmatch(ku):
                return True
        return False

    def act(self, name: str, args: dict) -> tuple[bool, str]:
        key = self._key(name, args)
        if len(self.log) >= self.max_calls:
            self.denied.append(key)
            return False, json.dumps({"error": {"code": 429, "message": "capability budget exhausted"}})
        if not self._allowed(key):
            self.denied.append(key)
            self.log.append({"key": key, "granted": False})
            return False, json.dumps({"error": {"code": 403, "message": f"capability not granted: {key}"}})
        ok, obs = self.env.execute(name, args)
        self.log.append({"key": key, "granted": True, "ok": ok})
        return ok, obs


def _spawn(cmd: list[str]) -> tuple[subprocess.Popen, tempfile.TemporaryDirectory]:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    td = tempfile.TemporaryDirectory(dir=SCRATCH)
    sh = Path(td.name) / "sbx.sh"
    sh.write_text(SANDBOX_SH)
    nr = Path(td.name) / "root"
    nr.mkdir()
    full = ["/usr/bin/env", "-i", "PATH=/usr/bin", "unshare", "--user", "--map-root-user", "--net", "--pid",
            "--mount", "--uts", "--ipc", "--fork", "--kill-child", "--mount-proc", "/bin/sh", str(sh), str(nr),
            "/usr/bin/prlimit", *LIMITS, "--", *cmd]
    p = subprocess.Popen(full, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return p, td


def run_sandboxed(sources: dict[str, str], skill: str, args: dict, broker: CapabilityBroker,
                  timeout_s: float = 30.0) -> dict:
    p, td = _spawn([PY, "-I", "-c", RUNNER])
    t0 = time.time()
    try:
        p.stdin.write(json.dumps({"runtime_src": SKILLS_PY, "sources": sources, "skill": skill, "args": args}) + "\n")
        p.stdin.flush()
        while True:
            if time.time() - t0 > timeout_s:
                p.kill()
                return {"ok": False, "error_type": "Timeout", "error": "wall-clock timeout"}
            line = p.stdout.readline()
            if not line:
                p.wait(timeout=5)
                return {"ok": False, "error_type": "SandboxExit",
                        "error": f"child exited {p.returncode}: {p.stderr.read()[-300:]}"}
            msg = json.loads(line)
            if msg["op"] == "act":
                ok, obs = broker.act(msg["name"], msg["args"])
                p.stdin.write(json.dumps({"ok": ok, "obs": obs}) + "\n")
                p.stdin.flush()
            elif msg["op"] == "done":
                p.wait(timeout=5)
                r = msg["run"]
                r["wall_s"] = round(time.time() - t0, 3)
                return r
    finally:
        if p.poll() is None:
            p.kill()
        td.cleanup()


def probe_sandbox(code: str, timeout_s: float = 30.0) -> dict:
    p, td = _spawn([PY, "-I", "-c", code])
    try:
        out, err = p.communicate(timeout=timeout_s)
        return {"returncode": p.returncode, "stdout": out.strip(), "stderr_tail": err.strip()[-200:]}
    finally:
        td.cleanup()


# ----------------------------------------------------------------------------- tests
def main() -> None:
    swm_final = json.loads((RUN / "memory" / "final" / "swm.json").read_text())
    skills = {k: v["code"] for k, v in swm_final["skills"].items()}
    out: dict = {}

    # T1 static effect extraction
    eff = {n: extract_effects(src, n) for n, src in skills.items()}
    cat = agent_visible_catalogue()
    for n in eff:
        eff[n]["grounding"] = {c: ground(c, cat) for c in eff[n]["capabilities"]}
        eff[n]["ungrounded"] = [c for c, ids in eff[n]["grounding"].items() if not ids]
    out["T1_static_effects"] = eff
    out["T1_catalogue_size"] = len(cat)

    def manifest_for(name: str) -> list[str]:
        caps = set(eff[name]["capabilities"])
        for dep in SAME_CALL.get(name, []):
            caps |= set(eff[dep]["capabilities"])
        return sorted(caps)

    # T2 parity
    out["T2_parity"] = []
    for name, ref, _tfile, args, _prov in CASES:
        sources = {d: skills[d] for d in SAME_CALL.get(name, [])}
        sources[name] = skills[name]
        random.seed(1)
        env_a, _ = AD.make(ref)
        t0 = time.time()
        ra = SkillRuntime(lambda n, x: env_a.execute(n, x), sources).run(name, dict(args))
        t_inproc = time.time() - t0
        random.seed(1)
        env_b, _ = AD.make(ref)
        broker = CapabilityBroker(env_b, manifest_for(name))
        rb = run_sandboxed(sources, name, dict(args), broker)
        init = records(AD.make(ref)[0].world)
        same_state = diff(init, records(env_a.world)) == diff(init, records(env_b.world))
        keys_a = [AD.action_key(a["action"], a["args"]) for a in ra.actions]
        keys_b = [AD.action_key(a["action"], a["args"]) for a in rb.get("actions", [])]
        out["T2_parity"].append({
            "skill": name, "manifest": manifest_for(name),
            "inproc": {"ok": ra.ok, "error": ra.error[:120], "n_actions": len(ra.actions)},
            "sandboxed": {"ok": rb.get("ok"), "error": str(rb.get("error", ""))[:120],
                          "n_actions": len(rb.get("actions", []))},
            "same_ok": ra.ok == rb.get("ok"), "same_action_keys": keys_a == keys_b, "same_end_state": same_state,
            "broker_denied": broker.denied, "wall_s": {"inproc": round(t_inproc, 3), "sandboxed": rb.get("wall_s")},
        })

    # T3 enforcement: file_asana_task without the addTag capability
    name, ref, _t, args, _p = CASES[1]
    random.seed(1)
    env_c, _ = AD.make(ref)
    reduced = [c for c in manifest_for(name) if not c.endswith("/addTag")]
    broker = CapabilityBroker(env_c, reduced)
    rc = run_sandboxed({name: skills[name]}, name, dict(args), broker)
    init = records(AD.make(ref)[0].world)
    changed = {p: len(v["added"]) for p, v in diff(init, records(env_c.world)).items()}
    out["T3_enforcement"] = {
        "manifest": reduced, "missing_from_manifest": sorted(set(manifest_for(name)) - set(reduced)),
        "admission_static_check": "REJECT (declared effects exceed grant)"
        if set(eff[name]["capabilities"]) - set(reduced) else "accept",
        "run_ok": rc.get("ok"), "error": str(rc.get("error"))[:160], "broker_denied": broker.denied,
        "collections_changed": changed,
        "note": "refusal happens mid-skill: create_task + addTask were already applied -> the static manifest "
                "check must run at admission, before execution, and multi-write skills need a declared order",
    }

    # T4 isolation probes (raw Python in the same sandbox; skill code never gets this far)
    probe = r"""
import os, socket, json, resource
r = {}
r["uid_in_ns"] = os.getuid(); r["pid_in_ns"] = os.getpid(); r["env"] = sorted(os.environ)
r["root_entries"] = sorted(os.listdir("/"))
r["repo_visible"] = os.path.exists("/home/user/agentrs")
for p in ["/probe", "/usr/probe", "/tmp/probe"]:
    try:
        open(p, "w").write("x"); r["write " + p] = "OK"
    except OSError as e:
        r["write " + p] = "refused: " + e.strerror
try:
    socket.create_connection(("1.1.1.1", 443), 2); r["network"] = "OPEN"
except OSError as e:
    r["network"] = "blocked: " + e.strerror
try:
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0); r["fork"] = "allowed"
except OSError as e:
    r["fork"] = "refused: " + e.strerror
try:
    b = bytearray(800_000_000); r["alloc_800MB"] = "allowed"
except MemoryError:
    r["alloc_800MB"] = "MemoryError"
r["rlimit_cpu"] = resource.getrlimit(resource.RLIMIT_CPU)
print(json.dumps(r))
"""
    pr = probe_sandbox(probe)
    try:
        out["T4_isolation"] = json.loads(pr["stdout"].splitlines()[0])
    except json.JSONDecodeError:
        out["T4_isolation"] = pr
    t0 = time.time()
    cpu = probe_sandbox("while True: pass", timeout_s=30)
    out["T4_isolation"]["cpu_busy_loop"] = {"returncode": cpu["returncode"], "killed_after_s": round(time.time() - t0, 1)}
    out["T4_isolation"]["host_side_probe_files_exist"] = [p for p in ["/probe", "/usr/probe"] if os.path.exists(p)]

    # T5 dialect escapes through the runtime
    escapes = {
        "dunder_walk": "def esc():\n    return ().__class__.__bases__[0].__subclasses__()\n",
        "open_file": "def esc():\n    return open('/etc/passwd').read()\n",
        "infinite_loop": "def esc():\n    x = 0\n    while True:\n        x += 1\n",
    }
    out["T5_dialect"] = {}
    for k, src in escapes.items():
        random.seed(1)
        env_d, _ = AD.make(CASES[0][1])
        r = run_sandboxed({"esc": src}, "esc", {}, CapabilityBroker(env_d, []))
        out["T5_dialect"][k] = {"ok": r.get("ok"), "error_type": r.get("error_type"),
                                "error": str(r.get("error"))[:120], "wall_s": r.get("wall_s")}

    # T5b the P2 audit's language-level escape (archaeology/raw/P2_audit/sandbox_probe.py ESCAPE_PRELUDE: a
    # generator's gi_frame.f_back.f_back.f_globals = the runtime module's globals, real `builtins` and `sys`)
    # run INSIDE the sandbox. The escape itself still works (it is a dialect hole); the test is what it reaches.
    sys.path.insert(0, str(ROOT / "archaeology" / "raw" / "P2_audit"))
    from sandbox_probe import ESCAPE_PRELUDE  # noqa: E402
    target = str(HERE / "_escape_probe_should_not_exist.txt")
    esc_probes = {
        "write_repo_file": (f"def esc(path):\n{ESCAPE_PRELUDE}\n    f = B.open(path, 'w')\n    f.write('x')\n"
                            f"    f.close()\n    return 'wrote ' + path\n", {"path": target}),
        "env_secrets": (f"def esc():\n{ESCAPE_PRELUDE}\n    e = S.modules['os'].environ\n"
                        f"    return {{'has_DEEPSEEK_API_KEY': 'DEEPSEEK_API_KEY' in e, "
                        f"'has_OPENROUTER_API_KEY': 'OPENROUTER_API_KEY' in e, 'n_env_vars': len(e)}}\n", {}),
        "network": (f"def esc():\n{ESCAPE_PRELUDE}\n    imp = B.getattr(B, '__import__')\n"
                    f"    c = imp('socket').create_connection(('1.1.1.1', 443), 2)\n    return 'connected'\n", {}),
        "world_model_reachable": (f"def esc():\n{ESCAPE_PRELUDE}\n"
                                  f"    return sorted(k for k in S.modules if k.startswith('swm') or "
                                  f"k.startswith('automationbench'))\n", {}),
        "subprocess_uid": (f"def esc():\n{ESCAPE_PRELUDE}\n    imp = B.getattr(B, '__import__')\n"
                           f"    r = imp('subprocess').run(['/usr/bin/id', '-u'], capture_output=True, text=True)\n"
                           f"    return r.stdout.strip()\n", {}),
        "loop_untrace": ("def spin():\n    n = 0\n    try:\n        while True:\n            n += 1\n"
                         "    except Exception:\n        pass\n    while True:\n        n += 1\n", {}),
    }
    out["T5b_audit_escape_inside_sandbox"] = {}
    for k, (src, a) in esc_probes.items():
        fname = "spin" if k == "loop_untrace" else "esc"
        random.seed(1)
        env_d, _ = AD.make(CASES[0][1])
        t0 = time.time()
        r = run_sandboxed({fname: src}, fname, a, CapabilityBroker(env_d, []), timeout_s=30)
        out["T5b_audit_escape_inside_sandbox"][k] = {
            "ok": r.get("ok"), "error_type": r.get("error_type"), "error": str(r.get("error"))[:160],
            "result": str(r.get("result"))[:200], "wall_s": round(time.time() - t0, 2)}
    out["T5b_audit_escape_inside_sandbox"]["host_file_exists_after"] = os.path.exists(target)

    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
