"""Build code variants of swm2.skills for the per-change ablation (no source file outside this directory is edited).

variants/<name>/swm2/__init__.py is a namespace shim: ``swm2.skills`` resolves to the variant copy, every other
swm2 sub-package (sandbox, knowledge, runtime, ...) to the real src/swm2. Each variant is the code of commit 4bc65de
(the reviewed state) with zero or more changes of the 414878a..4bc65de diff reverted, textually, hunk by hunk.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]                       # /home/user/agentrs
TRACK = REPO / "swm"
VAR = HERE / "variants"
FINAL, BASE = "4bc65de", "414878a"

# change id -> list of (file, text in 4bc65de, text it had before) ; reverting = replacing new by old
CHANGES: dict[str, list[tuple[str, str, str]]] = {
    "C1_ab_volatile": [("ab.py",
        '''"CreatedDate", "LastModifiedDate", "SystemModstamp", "raw", "snippet", "size_estimate",
                "modified_at", "modifiedAt", "created_date", "last_modified_date", "createdDate",
                "lastModifiedDate", "created_time", "updated_time"}''',
        '''"CreatedDate", "LastModifiedDate", "SystemModstamp", "raw", "snippet", "size_estimate"}''')],
    "C2_reference_only": [("admission.py",
        '''    gen = generated_ids(es, only=None if keep is None else {j for j, s in enumerate(steps) if s.i in keep})''',
        '''    gen = generated_ids(es)''')],
    "C3_per_instance_literals": [("admission.py",
        '''        if len({t.instance_ref for t in traces}) > 1:
            # per-instance classes: observation-copied text present in only some instances is instance data
            per = [{x["value"]: x["cls"] for x in classify_literals(rec.code, [t], name=rec.name)} for t in traces]
            for x in lits:
                cls = [p.get(x["value"], "unseen") for p in per]
                if x["cls"] == "observation" or "observation" in cls:
                    x["cls"] = "observation" if "unseen" in cls else "observation-constant"
''', "")],
    "C4_gate_meta": [("admission.py",
        '''        rec.meta = {**rec.meta, "gate_mode": mode, "gate_namespace": namespace}\n''', "")],
    "C6_l2_failure_blocks": [("admission.py",
        '''    failed = sorted({r.instance_ref for r in l2 if r.verdict == "fail"})
    if failed:
        # a known failing regression case blocks promotion (maintain.rerun would mark the skill suspect anyway)
        reasons.append(f"L2 blocked: failed on {failed}; passed on {sorted(passed)}: "
                       + "; ".join(f"{r.instance_ref} {r.reasons[:1]}" for r in l2 if r.verdict == "fail"))
        library.save(rec, f"skill {rec.record_id}: L2 failure recorded")
    elif len(passed) >= L2_MIN_INSTANCES:''',
        '''    if len(passed) >= L2_MIN_INSTANCES:''')],
    "C7_dialect_strict": [("dialect.py", "json.loads(text, strict=False)   # placeholders are control characters",
                           "json.loads(text)")],
    "C8_discovery_cid": [("discovery.py",
        '''        if entry is not None:
            cid = entry.id
        else:
            ids = cat.ground(ak) if " " not in ak else []
            cid = ids[0] if len(ids) == 1 and ids[0] in cat.by_id else ak''',
        '''        cid = entry.id if entry is not None else ak''')],
    "C9_arg_strings": [("discovery.py",
        '''            arg_text.extend(str(v).lower() for v in _arg_strings(s.args))      # unescaped text the agent wrote\n''',
        "")],
    "C11_ground_args_escape": [("generalize.py",
        '''            esc = json.dumps(s, ensure_ascii=False)[1:-1]          # the same text as it appears inside JSON
            for st in (trace.steps if trace else []):
                in_obs = bool(s) and (s in st.obs or esc in st.obs)
                a = json.dumps(st.args, ensure_ascii=False)
                in_args = bool(s) and (s in a or esc in a or json.dumps(esc, ensure_ascii=False)[1:-1] in a)
                if in_obs or in_args:
                    hit = f"step {st.i} ({'observation' if in_obs else 'agent request'})"
                    break''',
        '''            for st in (trace.steps if trace else []):
                if s and (s in st.obs or s in json.dumps(st.args, ensure_ascii=False) or
                          json.dumps(s)[1:-1] in st.obs):
                    hit = f"step {st.i} ({'observation' if s in st.obs or json.dumps(s)[1:-1] in st.obs else 'agent request'})"
                    break''')],
    "C12_calllog_refresh": [("library.py",
        '''            if c is None:                       # another LLMCallLog object may have appended to the same file
                self.call_log.refresh()
                c = self.call_log.get(cid)
''', "")],
    "C13_gate_observation_memo": [("static_gate.py",
        '''                       if lit.context not in ("message",) and lit.value.lower() in vv} |
                      {x["value"] for x in lits if x.get("cls") == "observation"})''',
        '''                       if lit.context not in ("message",) and lit.value.lower() in vv})''')],
    "C14_case_holds_survive": [("static_gate.py",
        '''    rec.holds = rep.holds + list(rec.meta.get("case_holds") or [])     # holds found outside the gate survive''',
        '''    rec.holds = rep.holds''')],
    # learner_tools.py is a NEW file in the diff; these are its two L2-binding rules, removed one at a time
    "LT1_l2_default_fill": [("learner_tools.py",
        '''                if args is not None:
                    # a parameter the request does not express takes its declared default; an empty value
                    # (no cc, no options) stays empty; anything else cannot be derived LLM-free
                    for k, v in l1[0].args.items():
                        if k in args:
                            continue
                        if k in defaults:
                            args[k] = defaults[k]
                        elif v in ([], {}, None, ""):
                            args[k] = v
''', "")],
    "LT2_l2_skip_generated": [("learner_tools.py",
        '''                gen = generated_ids(trace_steps(self.traces.get(o.trace_id), self.adapter))
                txt = json.dumps(args, ensure_ascii=False)
                dep = sorted(g for g in gen if g in txt)
                if dep:
                    rec.meta.setdefault("l2_unbound", []).append(
                        f"{o.unit_id}: depends on id(s) generated by earlier writes {dep[:3]}")
                    continue
''', "")],
}


def git_show(commit: str, rel: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), "show", f"{commit}:swm/src/swm2/skills/{rel}"], check=True,
                          capture_output=True, text=True).stdout


def build(name: str, revert: list[str], *, base_files: bool = False) -> Path:
    root = VAR / name
    shutil.rmtree(root, ignore_errors=True)
    pkg = root / "swm2" / "skills"
    pkg.mkdir(parents=True)
    (root / "swm2" / "__init__.py").write_text(
        "import os\n__path__ = [os.path.dirname(__file__), %r]\n" % str(TRACK / "src" / "swm2"))
    files = subprocess.run(["git", "-C", str(REPO), "ls-tree", "--name-only", f"{FINAL}:swm/src/swm2/skills/"],
                           check=True, capture_output=True, text=True).stdout.split()
    for f in files:
        txt = git_show(FINAL, f)
        if base_files and f in ("ab.py", "admission.py", "dialect.py", "discovery.py", "equivalence.py",
                                "generalize.py", "library.py", "static_gate.py"):
            txt = git_show(BASE, f)
        (pkg / f).write_text(txt)
    for cid in revert:
        for f, new, old in CHANGES[cid]:
            p = pkg / f
            t = p.read_text()
            n = t.count(new)
            if n < 1:
                raise SystemExit(f"{name}: change {cid}: text not found in {f}")
            p.write_text(t.replace(new, old))
    ab = pkg / "ab.py"
    ab.write_text(ab.read_text().replace("TRACK_ROOT = Path(__file__).resolve().parents[3]",
                                         f"TRACK_ROOT = Path({str(TRACK)!r})"))
    return root


SMOKE_TIME = ["C9_arg_strings", "C11_ground_args_escape", "C6_l2_failure_blocks", "LT1_l2_default_fill",
              "LT2_l2_skip_generated", "C2_reference_only", "C3_per_instance_literals"]


def main() -> None:
    names = {"final": []}
    for cid in CHANGES:
        names[f"final-minus-{cid}"] = [cid]
    # reconstruction of the code that produced summary.json (inferred from the records; see README in out/)
    names["smoke_reconstructed"] = SMOKE_TIME
    for cid in SMOKE_TIME:
        names[f"smoke_plus-{cid}"] = [c for c in SMOKE_TIME if c != cid]
    for n, rv in names.items():
        build(n, rv)
    build("base414878a", [], base_files=True)
    print("\n".join(sorted(p.name for p in VAR.iterdir())))


if __name__ == "__main__":
    sys.exit(main())
