"""Fill the Phase 3 registry entry from PHASE3_PREREG_DRAFT section 8 and append it to EXPERIMENT_REGISTRY.json.

usage: p3_register.py <repo crucible6 dir> <salts receipt> <pool receipt> <o2 evidence dir> <evidence rel dir> <lane> <suite result> [--write]
Without --write it only fills and validates (prints the problems and the criteria fingerprint).
Reads public receipts only (commitments, hashes); never the sealed directory.
"""
import datetime
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

C6 = Path(sys.argv[1]).resolve()
salts = json.loads(Path(sys.argv[2]).read_text())
pool = json.loads(Path(sys.argv[3]).read_text())
EV = Path(sys.argv[4])
EV_REL = sys.argv[5]
LANE = sys.argv[6]
SUITE = sys.argv[7]
WRITE = "--write" in sys.argv
sys.path.insert(0, str(C6 / "src"))
sys.path.insert(0, str(C6 / "experiments" / "discovery" / "phase3"))
from crucible6.evalx import registry as R  # noqa: E402
import protocol as PR  # noqa: E402

EXP = "G3-P3-A2-elementary-discovery-v1"
repo = C6.parent
git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, check=True).stdout.strip()
# C = the final code commit (D6-114). Later commits on feat are documents/scripts only: the pinned trees at HEAD must
# equal C's, which is what the registry pins (the registration commit then sits on top of HEAD).
C = git("rev-parse", "8c0f632d2")
src_tree, exp_tree = git("rev-parse", f"{C}:crucible6/src"), git("rev-parse", f"{C}:crucible6/experiments")
assert (git("rev-parse", "HEAD:crucible6/src"), git("rev-parse", "HEAD:crucible6/experiments")) == (src_tree, exp_tree), \
    "HEAD's pinned trees differ from the final code commit C"
proposal = git("rev-parse", "ed3f1abb8")

summ = json.loads((EV / "summary.json").read_text())
prov = json.loads((EV / "provenance.json").read_text())
assert summ["complete"] and summ["all_bit_equivalent"] and summ["registration_grade"] and summ["one_commit"], summ.keys()
assert prov["clean"] and prov["clean_at_end"] and prov["worktree_status_porcelain"] == []
assert prov["commit"] == C, (prov["commit"], C)
assert prov["trees"] == {"crucible6/src": src_tree, "crucible6/experiments": exp_tree}
assert prov["protocol_sha256"] == PR.protocol_sha256()
# D6-114 ruling 3: the salts and the pool were made once at 97d1ec1e2; only start_moved.py and phase3_driver.py changed
RC = salts["code_commit"]
assert pool["code_commit"] == RC == git("rev-parse", "97d1ec1e2")
CHANGED = sorted(git("diff", "--name-only", RC, C, "--", "crucible6/src", "crucible6/experiments").split())
assert CHANGED == ["crucible6/experiments/discovery/phase3/phase3_driver.py",
                   "crucible6/src/crucible6/discovery/start_moved.py"], CHANGED
assert salts["protocol_sha256"] == PR.protocol_sha256() == pool["protocol_sha256"]
assert salts["experiment"] == EXP == pool["experiment"] and pool["n_worlds"] == PR.TRAIN_POOL_WORLDS
assert all(v["overlap"] == 0 for v in pool["disjoint_from"].values())
sums_sha = hashlib.sha256((EV / "SHA256SUMS").read_bytes()).hexdigest()
PM = json.loads(Path(PR.RUNS_ROOT, "pools", "manifest.json").read_text())["pools"]
assert PM["train"]["content_sha256"] == pool["content_sha256"] and PM["train"]["seed_commitment"] == pool["seed_commitment"]
assert PM["familiar"]["n_worlds"] == 5 * PR.FAMILIAR_PER_TYPE and PM["start_moved"]["n_worlds"] == PM["familiar"]["n_worlds"]
FAM = (f"familiar {PM['familiar']['n_worlds']} worlds, content {PM['familiar']['content_sha256']}, skipped unmovable "
       f"{PM['familiar']['skipped_unmovable']}; start-moved {PM['start_moved']['n_worlds']} worlds, content "
       f"{PM['start_moved']['content_sha256']}")

draft = (C6 / "docs" / "PHASE3_PREREG_DRAFT.md").read_text()
sec8 = draft[draft.index("## 8. The would-be registry entry"):draft.index("### 8.1 Validation")]
block = sec8[sec8.index("```json") + len("```json"):sec8.rindex("```")]
entry = json.loads(block)
now = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()

fills = {
    "protocol_sha256": PR.protocol_sha256(),
    "crucible6/src tree": src_tree,
    "crucible6/experiments tree": exp_tree,
    "commit of the reviewed final draft": f"{proposal} (revision 6, c6/p3-1; reviewed by WS-REV2's closure check 445a3d682; "
                                          f"merged into feat, section 7 states updated by the lead at {C[:9]})",
    "DECISION_LOG entry approving registration": "DECISION_LOG D6-113 (lead approval of registration, draft 6.7 step 1)",
    "train salt commitment": salts["commitments"]["train"],
    "train pool content sha256": pool["content_sha256"],
    "train pool seed-list commitment": pool["seed_commitment"],
    "eval salt commitment": salts["commitments"]["eval"],
    "confirm salt commitment": salts["commitments"]["confirm"],
    "O2 equivalence evidence: source commit C": C,
    "O2 equivalence evidence: src and experiments tree hashes at C": f"crucible6/src {src_tree}; crucible6/experiments {exp_tree}",
    "O2 equivalence evidence: protocol_sha256 at C": prov["protocol_sha256"],
    "O2 equivalence evidence: remote-protocol schema hash": prov["learner_process_schema_sha256"],
    "O2 equivalence evidence: sha256 of its SHA256SUMS": sums_sha,
    "O2 equivalence evidence: directory under crucible6/evidence/raw/": EV_REL,
}
REG_RECORD = {
    "by": "lead",
    "decision": "D6-113 (approval); this commit is the registration (draft 6.7 step 4)",
    "registration_commit_parent": git("rev-parse", "HEAD"),
    "final_code_commit": C,
    "lead_checks": [
        f"protocol_sha256 recomputed at C ({C[:9]}) from experiments/discovery/phase3/protocol.py = entry = O2 evidence = both receipts",
        "training_code_trees = C's crucible6/src and crucible6/experiments trees",
        f"full suite at C ({C[:9]}; CPUs 24-27,80-83, -n 7): {SUITE}",
        "O2 equivalence evidence at C from a clean detached worktree: complete, one commit, all_bit_equivalent (12/12, 0 mismatches), "
        "registration_grade, worktree clean at start and end; the scripted path VERIFIED on both paths",
        f"salts generated once by p3_seal.py init-salts at {RC[:9]} (before C6-P3-1 was found); only the public "
        "receipt (commitments) was read",
        f"training pool built once by p3_seal.py build-train-pool at {RC[:9]}: {pool['n_worlds']} worlds, overlap 0 with "
        f"{len(pool['disjoint_from'])} other sealed or development sets",
        f"code between {RC[:9]} and C: only {', '.join(CHANGED)} changed (C6-P3-1, D6-114); the sealing script, the "
        "protocol module, the world generators and the pool code are identical, protocol_sha256 unchanged",
        f"familiar and start-moved sets derived at C by phase3_driver.py pools: {FAM}",
        "learner seeds 50-55 and 60-65 re-checked unused: no run directory named -s50..-s55 / -s60..-s65 (or seed50..65) "
        "under /workspace/crucible6-runs (depth 7), no seed key 50-55 / 60-65 in run, config, status, state or launch records "
        "(depth 6), none in the registry",
        "every [[SLOT in the entry filled; validate_entry = [] and validate_registry ok",
    ],
    "lanes": f"Phase 3 runs on CPUs {LANE} (never 0-23, 56-79, 48-55 or 96-103); the lead keeps 24-27,80-83",
    "o2_evidence": EV_REL,
}


def fill(o):
    if isinstance(o, dict):
        return {k: fill(v) for k, v in o.items()}
    if isinstance(o, list):
        return [fill(v) for v in o]
    if isinstance(o, str) and "[[SLOT" in o:
        m = re.fullmatch(r"\[\[SLOT: (.+?) — filled by .+\]\]", o)
        assert m, o
        name = m.group(1)
        name = re.sub(r" \(b0be7383.*\)$", "", name)
        if name == "registration record (lead checks, decision id)":
            return REG_RECORD
        assert name in fills, name
        return fills[name]
    return o


entry = fill(entry)
entry["status"] = f"registered {now} (approval D6-113); primary training not started"
entry["registered_at"] = now
txt = json.dumps(entry)
assert "[[SLOT" not in txt and "SLOT:" not in txt
probs = R.validate_entry(entry)
print("validate_entry:", probs)
reg = R.load(C6 / "docs" / "EXPERIMENT_REGISTRY.json")
assert EXP not in [e["id"] for e in reg["experiments"]]
reg["experiments"].append(entry)
vr = R.validate_registry(reg)
print("validate_registry:", vr)
print("criteria_fingerprint:", R.criteria_fingerprint(entry))
print("o2 SHA256SUMS sha256:", sums_sha)
if WRITE:
    assert not probs and vr["ok"]
    assert git("status", "--porcelain") == "", "repo must be clean before writing"
    (C6 / "docs" / "EXPERIMENT_REGISTRY.json").write_text(R.dumps(reg))
    print("written", now)
