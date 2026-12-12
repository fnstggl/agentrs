"""Independent audit of the SWM3 experience pipeline (src/swm2/experience, hooks in src/swm2/core/system.py).

Audited tree: commit 23285a606 (experience package unchanged in the working tree at audit time).

Convention: every test asserts the *expected / secure* behaviour.
* tests named ``test_ok_*``     -- the claim held when attacked (they pass today);
* tests named ``test_defect_*`` -- a real break: they FAIL today and pass once the defect is fixed.

No LLM / API calls; fakes only. The backfilled system is copied to a temp dir before it is read.
"""
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SWM = HERE.parents[2]
for _p in (str(SWM / "src"), str(HERE.parent / "experience")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from xp_helpers import (HOST, PEOPLE, Harness, account, call, ep_fix, ep_note, ep_task, instruction, lookup,  # noqa: E402
                        raw, task_ok)

from swm2.core import SWMConfig, SWMv2  # noqa: E402
from swm2.core.fakes import ScriptedL1, ScriptedL2, ScriptedToyExecutor  # noqa: E402
from swm2.envs.toy import ToyShopDev  # noqa: E402
from swm2.experience import all_experiences, render  # noqa: E402
from swm2.experience.audit import audit  # noqa: E402
from swm2.experience.extract import reusable_part  # noqa: E402

WORKER = HERE / "audit_xp_worker.py"
BACKFILL = SWM / "results" / "swm3" / "backfill" / "system"
SLOT = re.compile(r"<[a-z]+(?:_\d+)?>")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


# ====================================================================================== backfilled real system (copy)
@pytest.fixture(scope="module")
def bf(tmp_path_factory):
    if not BACKFILL.is_dir():
        pytest.skip("results/swm3/backfill/system not present")
    root = tmp_path_factory.mktemp("bf") / "system"
    shutil.copytree(BACKFILL, root, symlinks=True)
    eps = {}
    for p in sorted(glob.glob(str(root / "episodes" / "*.json"))):
        t = json.loads(Path(p).read_text())
        eps[t["evidence_id"]] = t
    pay = {}
    for p in glob.glob(str(root / "knowledge" / "entries" / "example" / "*.payload.json")):
        d = json.loads(Path(p).read_text())
        if d.get("format") == "swm3.experience/1":
            pay[os.path.basename(p)[: -len(".payload.json")]] = d
    return root, eps, pay


def _raw_files(root, sub):
    return [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(root / "experience" / sub / "*.json")))]


def test_ok_backfill_independent_accounting_agrees_with_their_audit(bf):
    """My own checker from the raw files (no call into swm2.experience.audit.audit for the verdict)."""
    root, eps, pay = bf
    outc = {d["episode_id"]: d for d in _raw_files(root, "outcomes")}
    assoc = {(a["episode_id"], a["experience_id"]) for a in _raw_files(root, "associations")}
    full = [ev for ev, t in eps.items() if isinstance(t["feedback"].get("score"), (int, float))
            and t["feedback"]["score"] >= 1.0]
    mine = {"own": 0, "association": 0, "skip": 0}
    bad = []
    for ev in full:
        own = [x for x, d in pay.items() if d["polarity"] == "positive"
               and any(s["episode"] == ev and s.get("role") == "origin" for s in d["sources"])]
        sup = [x for x, d in pay.items() if d["polarity"] == "positive"
               and any(s["episode"] == ev and s.get("role") != "origin" for s in d["sources"])]
        skip = (outc.get(ev) or {}).get("skip_reason")
        if len(own) + len(sup) + bool(skip) != 1 or any((ev, x) not in assoc for x in sup):
            bad.append(ev)
            continue
        mine["own" if own else "association" if sup else "skip"] += 1
    assert not bad
    assert set(eps) == {d["episode_id"] for d in _raw_files(root, "raw")} == set(outc)  # every episode: record + outcome
    assert {j["state"] for j in _raw_files(root, "jobs")} == {"done"}
    r = subprocess.run([sys.executable, "-m", "swm2.experience.audit", str(root)], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(SWM / "src")}, timeout=300)
    theirs = json.loads(r.stdout)
    assert r.returncode == 0 and theirs["accounted"] == mine and theirs["full_score_episodes"] == len(full)


def test_ok_backfill_every_experience_resolves_to_real_transitions(bf):
    root, eps, pay = bf
    raws = {d["episode_id"]: d for d in _raw_files(root, "raw")}
    assert pay
    for xid, d in pay.items():
        for s in d["sources"]:
            t = eps[s["episode"]]  # the episode trace exists
            assert t["feedback"]["id"] == s["feedback"] and t["feedback"]["score"] == s["score"] and t["ref"] == s["ref"]
            by_id = {x["id"]: x for x in raws[s["episode"]]["transitions"]}
            wm_ids = {x.get("id") for x in t.get("wm", {}).get("steps", [])}
            for tid in s["transitions"]:
                assert tid in by_id and tid in wm_ids, (xid, tid)
        # the pattern is the cited transitions, in order, with the same action keys (grounding)
        origin = d["sources"][0]
        by_id = {x["id"]: x for x in raws[origin["episode"]]["transitions"]}
        tids = list(origin["transitions"])
        n = 0
        for st in d["pattern"]:
            for _ in range(st.get("repeat", 1)):
                tr = by_id[tids[n]]
                n += 1
                assert tr["key"] == st["key"], xid
                if d["polarity"] == "positive":
                    assert tr["ok"], xid
                elif st["role"] == "fails":
                    assert not tr["ok"], xid
        # the raw record is the trace (action, arguments, outcome, observation)
        for ev in {s["episode"] for s in d["sources"]}:
            for a, b in zip(raws[ev]["transitions"], eps[ev]["transitions"]):
                assert (a["action"], a["args"], a["ok"], a["observation"]) == \
                       (b["action"], b["args"], b["ok"], str(b.get("observation") or ""))


def _world_text(t):
    return "\n".join(str(x.get("observation") or "") for x in t["transitions"]) + "\n" + \
        "\n".join(json.dumps(x.get("args")) for x in t["transitions"])


def _leaves(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield path + "." + str(k), str(k)
            yield from _leaves(v, path + "." + str(k))
    elif isinstance(x, list):
        for v in x:
            yield from _leaves(v, path + "[]")
    elif isinstance(x, (str, int, float)) and not isinstance(x, bool):
        yield path, str(x)


def test_ok_backfill_no_email_numeric_id_or_long_token_in_reusable_parts(bf):
    """E-mails, numeric ids (>= 3 digits) and id-shaped / long alphanumeric tokens that occur in the source
    episode's instruction, arguments or observations must not appear in the reusable part, brief or rendering."""
    root, eps, pay = bf
    hits = []
    for xid, d in pay.items():
        t = eps[d["sources"][0]["episode"]]
        world = t["instruction"] + "\n" + _world_text(t)
        md = (root / "knowledge" / "entries" / "example" / f"{xid}.md").read_text().split("Sources:")[0]
        md = "\n".join(ln for ln in md.splitlines() if not re.match(r"^(id|derived_from|evidence_for|where|scope):", ln))
        reusable = {k: v for k, v in reusable_part(d).items() if k not in ("signature", "format", "scope")}
        texts = [(p, v) for p, v in _leaves(reusable) if not p.endswith(".signature") and not p.endswith(".code")]
        texts += [("render", render(d, 4000)), ("md", md)]
        for path, val in texts:
            val = SLOT.sub(" ", val)
            if path in ("render", "md"):
                val = re.sub(r"Signature: \w+", " ", val)
            for m in EMAIL.finditer(val):
                hits.append(("email", xid, path))
            for tok in re.findall(r"[A-Za-z0-9][\w@-]*[A-Za-z0-9]", val):
                if path.endswith(".key") or path in ("render", "md") and re.search(re.escape(tok), " ".join(
                        s["key"] for s in d["pattern"])):
                    continue  # route text of the action key (API surface, not instance data)
                in_world = re.search(r"(?<!\w)" + re.escape(tok) + r"(?!\w)", world) is not None
                if re.fullmatch(r"\d{3,}", tok) and in_world and not re.fullmatch(r"[1-5]\d\d", tok):
                    hits.append(("numeric_id", xid, path))
                elif len(tok) >= 4 and re.search(r"\d", tok) and re.search(r"[A-Za-z]", tok) and in_world \
                        and not re.fullmatch(r"v\d+(\.\d+)*", tok):
                    hits.append(("alnum_id", xid, path))
                elif re.fullmatch(r"[0-9a-fA-F]{16,}", tok) and in_world:
                    hits.append(("long_hex", xid, path))
    assert not hits, sorted(set(hits))


def _longest_verbatim_run(goal, instruction):
    g = re.findall(r"<[a-z_0-9]+>|\w+", goal)
    inst = " " + " ".join(re.findall(r"\w+", instruction)).lower() + " "
    best = 0
    for a in range(len(g)):
        for b in range(a + 1, len(g) + 1):
            if g[b - 1].startswith("<") or (" " + " ".join(g[a:b]).lower() + " ") not in inst:
                break
            best = max(best, b - a)
    return best


def test_defect_backfill_goal_is_the_task_instruction_nearly_verbatim(bf):
    """Claim: no task-specific text in the reusable part. Observed: ``goal`` (rendered as the 'Goal:' line of every
    served experience) is the source task's instruction with regex masks; on the backfilled copy 100% of the goal's
    words are instruction words and 11 of 12 goals carry runs of >= 10 consecutive instruction words (max 28)."""
    root, eps, pay = bf
    runs = {xid: _longest_verbatim_run(d["goal"], eps[d["sources"][0]["episode"]]["instruction"])
            for xid, d in pay.items()}
    assert max(runs.values()) < 10, sorted(runs.items(), key=lambda kv: -kv[1])  # ids and run lengths only


# ====================================================================================== SWMv2.step, learner variants
class _RaisingLLM:
    def chat(self, *a, **kw):
        raise RuntimeError("learner backend down")


@pytest.mark.parametrize("mode", ["l2_disabled_by_config", "l2_llm_raises", "no_learner_llm", "no_l1_no_learner"])
def test_ok_step_stream_yields_experiences_independent_of_l2(tmp_path, mode):
    root = tmp_path / "s"
    dev = ToyShopDev(n_tasks=6, seed=0)
    cfg = SWMConfig(engine="E4", l3_every=0, **({"l2": False} if mode == "l2_disabled_by_config" else {}))
    learner = {"l2_disabled_by_config": ScriptedL2(), "l2_llm_raises": _RaisingLLM()}.get(mode)
    swm = SWMv2(root, cfg, executor_llm=ScriptedToyExecutor(), learner_llm=learner,
                l1_llm=None if mode == "no_l1_no_learner" else ScriptedL1())
    recs = [swm.step(dev, r) for r in dev.task_refs()[:6]]
    full = [f"toyshop:{r['episode']}" for r in recs if r["feedback"]["score"] >= 1.0]
    assert len(full) >= 4
    exps = all_experiences(swm.repo, None)
    accounted = [s["episode"] for e in exps if e.payload["polarity"] == "positive" for s in e.payload["sources"]]
    assert sorted(accounted) == sorted(full)  # each full-score episode exactly once, as origin or support
    for r in recs:
        assert r["experience"].get("results") or r["experience"].get("skip_reason")  # decided inside the step
        if mode in ("l2_disabled_by_config", "no_learner_llm", "no_l1_no_learner"):
            assert "l2" not in r
        else:
            assert r["l2"]["stopped"] == "error"
    rep = audit(root)
    assert rep["ok"] and rep["full_score_episodes"] == len(full) and rep["jobs"] == {"extract:done": 6}
    swm.close()


# ====================================================================================== SIGKILL at auditor-chosen points
def _worker(mode, root, *extra):
    r = subprocess.run([sys.executable, str(WORKER), mode, str(root), *extra], capture_output=True, text=True,
                       timeout=600)
    out = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() else None
    return r, out


@pytest.fixture(scope="module")
def harness_base(tmp_path_factory):
    r, out = _worker("harness", tmp_path_factory.mktemp("hb") / "s")
    assert r.returncode == 0, r.stderr[-2000:]
    return out


LOGICAL = ("exps", "signatures_unique", "jobs", "assoc", "held", "audit_ok", "violations")


@pytest.mark.parametrize("when", ["before", "after"])
@pytest.mark.parametrize("n", [1, 3, 4, 5, 7, 8, 9, 13, 21, 22, 24, 30, 31, 33])
def test_ok_sigkill_at_nth_rename_recovers_exactly_once(tmp_path, harness_base, n, when):
    """Real SIGKILL of a subprocess immediately before / after its n-th os.replace (33 renames in the armed part of
    the stream: repository commits, raw record, job file, association, held file, outcome). A new process recovers
    and re-receives the completion events; the logical records equal those of an uninterrupted run."""
    root = tmp_path / "s"
    r1, _ = _worker("harness", root, "--kill-replace", str(n), "--when", when)
    assert r1.returncode == -signal.SIGKILL, r1.stderr[-1000:]
    r2, out = _worker("harness", root)
    assert r2.returncode == 0, r2.stderr[-2000:]
    assert {k: out[k] for k in LOGICAL} == {k: harness_base[k] for k in LOGICAL}
    listed = [ev for _, srcs in out["exps"] for ev in srcs]
    assert len(listed) == len(set(listed)) and out["audit_ok"]
    r3, again = _worker("harness", root)  # a third start changes nothing
    assert again["head"] == out["head"] and {k: again[k] for k in LOGICAL} == {k: out[k] for k in LOGICAL}


@pytest.mark.parametrize("n,when", [(2, "after"), (6, "before"), (11, "after"), (15, "before"), (18, "after")])
def test_ok_sigkill_inside_swmv2_step_recovers_exactly_once(tmp_path, n, when):
    """SIGKILL at the n-th rename of the third task of a real SWMv2 stream (before its checkpoint): the restarted
    system re-runs the task under the same episode id; no episode is listed twice, the audit passes."""
    root = tmp_path / "s"
    r1, _ = _worker("system", root, "--kill-replace", str(n), "--when", when)
    assert r1.returncode == -signal.SIGKILL, r1.stderr[-1000:]
    r2, out = _worker("system", root)
    assert r2.returncode == 0, r2.stderr[-2000:]
    listed = [ev for _, srcs in out["exps"] for ev in srcs]
    assert len(listed) == len(set(listed)) and out["signatures_unique"] and out["audit_ok"] and not out["errors"]
    assert out["n_episodes"] == 4 and sorted(listed) == [f"toyshop:ep000{i}" for i in (1, 2, 3)]
    assert out["status"]["jobs"] == {"extract:done": 4}


@pytest.mark.parametrize("n", [3, 7, 22])
def test_defect_sigkill_before_rename_leaves_temp_files_forever(tmp_path, n):
    """LOW. ``atomic_write_json`` names its temp file after the pid; a kill between the write and the rename leaves
    ``.<name>.<pid>.tmp`` (a copy of episode data) under experience/ and nothing ever removes it."""
    root = tmp_path / "s"
    r1, _ = _worker("harness", root, "--kill-replace", str(n), "--when", "before")
    assert r1.returncode == -signal.SIGKILL
    _, out = _worker("harness", root)
    assert out["tmp_left"] == []


# ====================================================================================== duplicate completion events
def test_ok_duplicate_completion_events_are_noops(tmp_path):
    h = Harness(tmp_path)
    h.run(ep_task(1, "a"))
    r2 = ep_task(2, "b")
    h.run(r2)
    head, jobs = h.repo.head, h.jobs()
    for _ in range(3):
        assert h.xp.record(r2)["duplicate"] and h.xp.drain()["done"] == []
    h2 = h.restart()
    h2.xp.record(r2)
    assert h2.xp.recover()["done"] == [] and h2.repo.head == head and h2.jobs() == jobs
    (e,) = h2.exps()
    assert [s["episode"] for s in e.payload["sources"]] == ["crm:ep0001", "crm:ep0002"]
    assert len(h2.xp.files.associations()) == 1 and audit(tmp_path, h2.repo)["ok"]


def test_defect_redelivery_with_different_content_leaves_a_stale_experience(tmp_path):
    """LOW (bare pipeline API). ``record`` treats a second delivery of an episode id with different content as 'an
    earlier killed attempt' and displaces the raw record, but the experience already committed from the first
    delivery stays in the repository: the episode is then the origin of two experiences and the first one's evidence
    points at transitions that no longer exist (their own audit reports both)."""
    h = Harness(tmp_path)
    h.run(ep_task(1, "a"))
    h.l0(ep_note(1, "a"))
    h.xp.record(ep_note(1, "a"))
    h.xp.drain()
    rep = audit(tmp_path, h.repo)
    assert rep["ok"], sorted({v["problem"] for v in rep["violations"]})


# ====================================================================================== queue corruption
def _one_job_path(root):
    (p,) = (root / "experience" / "jobs").glob("*.json")
    return p


def test_ok_truncated_job_and_outcome_files_are_healed_on_restart(tmp_path):
    h = Harness(tmp_path)
    r = ep_task(1, "a")
    h.l0(r)
    h.xp.record(r)
    jp = _one_job_path(tmp_path)
    jp.write_text(jp.read_text()[:40])  # torn pending job
    h2 = h.restart()
    assert len(h2.xp.recover()["done"]) == 1 and len(h2.exps()) == 1
    head = h2.repo.head
    jp.write_text(jp.read_text()[:40])  # torn done job
    op = tmp_path / "experience" / "outcomes" / "ep0001.json"
    op.write_text(op.read_text()[:30])  # torn outcome
    h3 = h.restart()
    h3.xp.recover()
    assert [j["state"] for j in h3.jobs()] == ["done"] and h3.repo.head == head and len(h3.exps()) == 1
    assert audit(tmp_path, h3.repo)["ok"]


def test_ok_unknown_job_state_is_rerun_idempotently(tmp_path):
    h = Harness(tmp_path)
    h.run(ep_task(1, "a"))
    head = h.repo.head
    jp = _one_job_path(tmp_path)
    j = json.loads(jp.read_text())
    j["state"] = "zombie"
    jp.write_text(json.dumps(j))
    h2 = h.restart()
    h2.xp.recover()
    assert [j["state"] for j in h2.jobs()] == ["done"] and h2.repo.head == head and len(h2.exps()) == 1


@pytest.mark.parametrize("poison", [{"state": "pending"},
                                    {"state": "pending", "kind": "extract", "episode_id": "crm:ep0001", "id": "zz",
                                     "attempts": "x"}])
def test_defect_one_malformed_job_file_blocks_the_whole_queue(tmp_path, poison):
    """MEDIUM. A job file that is valid JSON but lacks ``kind`` / ``episode_id`` (or has a non-numeric ``attempts``)
    makes ``drain`` / ``recover`` / ``status`` raise (KeyError inside the error handler / ValueError). It sorts first,
    so no later episode is ever extracted; inside SWMv2 the error is only journaled ('experience_error')."""
    h = Harness(tmp_path)
    h.run(ep_task(1, "a"))
    (tmp_path / "experience" / "jobs" / "poison.json").write_text(json.dumps(poison))
    r2 = ep_note(2, "b")
    h.l0(r2)
    h.xp.record(r2)
    try:
        h.xp.drain()
        h.restart().xp.recover()
    except Exception:  # noqa: BLE001 -- the defect; the assertions below state what should have happened
        pass
    assert h.xp.files.outcome("crm:ep0002") is not None, "the well-formed job behind the malformed one never ran"
    assert len(h.exps()) == 2


def test_defect_duplicated_job_file_stays_pending_forever(tmp_path):
    """LOW. A copy of a job file under another name is run on every drain (idempotent) but the completion is saved
    under the job's own id, so the copy is reported as pending for ever."""
    h = Harness(tmp_path)
    r = ep_task(1, "a")
    h.l0(r)
    h.xp.record(r)
    jp = _one_job_path(tmp_path)
    shutil.copy(jp, jp.with_name("copy-" + jp.name))
    h.xp.drain()
    h.xp.drain()
    assert len(h.exps()) == 1  # (holds: no duplicate record)
    assert h.xp.status()["jobs"] == {"extract:done": 1} or h.xp.status()["jobs"] == {"extract:done": 2}


def test_defect_audit_passes_while_a_full_score_episode_has_a_failed_job(tmp_path):
    """MEDIUM (checker). The audit builds its episode list from ``episodes/*.json`` and readable raw records only.
    A full-score episode whose raw record is unreadable and that has no trace file (bare pipeline, or any deployment
    that does not keep traces) is invisible: its extract job is ``failed`` / not retryable, the repository holds its
    L0 episode entry with score 1.0, and ``audit`` still returns ok / exit 0."""
    h = Harness(tmp_path)
    r = ep_task(1, "a")
    h.l0(r)
    h.xp.record(r)
    rp = tmp_path / "experience" / "raw" / "ep0001.json"
    rp.write_text(rp.read_text()[:100])
    h.xp.drain()
    (job,) = h.jobs()
    assert job["state"] == "failed" and not job["retryable"] and not h.exps()
    assert not audit(tmp_path, h.repo)["ok"]


def test_defect_audit_accepts_hollow_experiences(tmp_path):
    """MEDIUM (checker). The audit checks accounting only: experiences with no pattern, no slots and no goal still
    'account' for their episodes."""
    h = Harness(tmp_path)
    for r in (ep_task(1, "a"), ep_note(2, "b")):
        h.run(r)
    for e in h.exps():
        with h.repo.transaction("hollow", t=9, author="learner/XP") as tx:
            c = tx.get(e.id)
            c.payload = {**c.payload, "pattern": [], "slots": {}, "goal": "", "services": [], "entities": []}
            c.body = ""
            tx.put(c)
    assert not audit(tmp_path, h.repo)["ok"]


# ====================================================================================== dedup / negatives
def test_defect_dedup_discards_the_pitfall_of_a_supporting_full_score_episode(tmp_path):
    """MEDIUM. When a full-score episode that contains an error->fix is deduplicated into an existing experience,
    its pitfall is dropped (only the origin's pitfalls are kept). Consequences: the error->fix knowledge of that
    full-score run is lost, and a negative experience with the same error->fix signature from a failed episode stays
    in ``held/`` for ever although the full-score contrast exists. With the two full-score episodes in the opposite
    order the negative is released -- the result depends on arrival order."""
    h = Harness(tmp_path)
    h.run(ep_task(1, "a"))          # full score, no error
    h.run(ep_fix(2, "b", 1.0))      # full score, error -> fix; same write pattern: associated
    h.run(ep_fix(3, "c", 0.5))      # failed episode with the same error -> fix
    (pos,) = h.exps("positive")
    assert [s["episode"] for s in pos.payload["sources"]] == ["crm:ep0001", "crm:ep0002"]
    assert pos.payload["pitfalls"], "the pitfall seen in full-score ep0002 was discarded by dedup"
    assert not h.xp.files.held() and len(h.exps("negative")) == 1


def test_defect_negative_cites_a_contrast_episode_that_never_showed_the_error(tmp_path):
    """LOW-MEDIUM (grounding). ``_contrast`` lists every full-score source of the positive experience that carries
    the pitfall, including supporting episodes whose own trace has no such error."""
    h = Harness(tmp_path)
    fix, plain = ep_fix(1, "b", 1.0), ep_task(2, "a")
    for r in (fix, plain, ep_fix(3, "c", 0.5)):
        h.run(r)
    (neg,) = h.exps("negative")
    raws = {r["episode_id"]: r for r in (fix, plain)}
    for s in neg.payload["sources"]:
        if s["role"] == "contrast":
            assert any(not t["ok"] for t in raws[s["episode"]]["transitions"]), s["episode"]


def test_ok_negatives_are_labelled_and_gated(tmp_path):
    h = Harness(tmp_path)
    h.run(ep_fix(1, "a", 0.5))
    assert not h.exps() and len(h.xp.files.held()) == 1  # no full-score contrast: not admitted
    oc = h.xp.files.outcome("crm:ep0001")
    assert oc["polarity"] == "negative" and oc["results"][0]["outcome"] == "held"
    h.run(ep_fix(2, "b", 1.0))
    (neg,) = h.exps("negative")
    assert "negative" in neg.tags and neg.payload["cause"] == "error_fix" and neg.brief.startswith("Pitfall")
    assert [p["role"] for p in neg.payload["pattern"]] == ["fails", "works"]
    text = render(neg.payload, 600)
    assert text.startswith("Pitfall seen while:") and "FAILS" in text and "WORKS" in text
    assert all(e.payload["consequences"]["score"] >= 1.0 for e in h.exps("positive"))


def test_defect_retired_experience_swallows_later_full_score_episodes(tmp_path):
    """MEDIUM. Dedup does not look at the entry's status: once an experience is retired, every later full-score
    episode with the same write pattern is 'associated' with the retired entry. Nothing servable is ever produced for
    that pattern again, and the audit (which reads entries of every status) still reports all episodes accounted."""
    from swm2.experience import experiences_for
    h = Harness(tmp_path)
    h.run(ep_task(1, "a"))
    (e,) = h.exps()
    with h.repo.transaction("retire", t=5, author="learner/L3") as tx:
        tx.retire(e.id, reason="auditor")
    h.run(ep_task(2, "b"))
    served = experiences_for(h.repo, instruction(PEOPLE["b"]), "crm/deals", 3)
    assert served or not audit(tmp_path, h.repo)["ok"]


# ====================================================================================== identifier / instance leaks
def _stored_text(h):
    out = []
    for e in h.exps():
        body = e.body.split("\n\nSources:")[0]
        out.append(json.dumps(reusable_part(e.payload)) + "\n" + e.brief + "\n" + body + "\n" + render(e.payload, 3000))
    assert out, "nothing was stored"
    return "\n".join(out)


_P = PEOPLE["a"]
LEAKS = {
    # value copied out of a longer observation leaf ("Dana Whitfield" -> "Whitfield"); not in the instruction
    "substring_of_observation_leaf": (
        "Create a follow-up task for the primary contact of account ACC_77812.",
        [call("GET", "accounts/ACC_77812/contacts", obs={"results": [{"id": _P["contact"], "name": "Dana Whitfield"}]}),
         call("POST", "tasks", body={"contact_id": _P["contact"], "last_name": "Whitfield"}, obs={"id": _P["task"]})],
        ["Whitfield"]),
    # an instance name used as a dictionary key of the request body
    "instance_name_as_argument_key": (
        "Set the quota of Northwind to 5000 seats.",
        [call("GET", "accounts", params={"q": "Northwind"}, obs={"results": [{"id": "ACC_77812", "name": "Northwind"}]}),
         call("POST", "quotas", body={"quotas": {"Northwind": 5000}}, obs={"ok": True})],
        ["Northwind"]),
    # an observation keyed by instance names -> `returns` and the slot table's `from.field`
    "observation_keyed_by_instance_names": (
        "Add a note to the account that has the gold tier.",
        [call("GET", "accounts", obs={"Northwind": {"id": "ACC_77812", "tier": "gold"},
                                      "Bluefjord": {"id": "ACC_20455", "tier": "basic"}}),
         call("POST", "notes", body={"account_id": "ACC_77812", "text": "gold tier confirmed"}, obs={"ok": True})],
        ["Northwind", "Bluefjord"]),
    # first names that are also 'sentence starter' words are never masked in the goal
    "person_names_that_are_common_words": (
        "Email the summary to Mark and to Will, then notify May of the result.",
        [call("POST", "messages", body={"to": "mark.b@northwind.example", "text": "Summary attached for review"},
              obs={"ok": True})],
        ["Mark", "Will", "May"]),
    # lower-case proper names in the instruction are never masked in the goal
    "lowercase_names_in_instruction": (
        "create a renewal task for northwind and tag the harborline deal",
        [call("POST", "tasks", body={"subject": "Renewal task for the customer", "tag": "renewal"}, obs={"ok": True})],
        ["northwind", "harborline"]),
    # a value read from a non-JSON observation is not recognised as observed data and is kept as a constant
    "value_from_plain_text_observation": (
        "Assign the open ticket to its account owner.",
        [{"action": "api_fetch", "args": {"method": "GET", "url": f"{HOST}/tickets/open"}, "ok": True,
          "observation": "Ticket 88123 owner: Castellanos (tier gold)"},
         call("POST", "assignments", body={"ticket": "88123", "owner": "Castellanos"}, obs={"ok": True})],
        ["Castellanos"]),
    # an instance slug in the URL path survives in the action key, the brief and the rendering
    "instance_slug_in_url_path": (
        "Archive the workspace of the gold account.",
        [call("GET", "accounts", obs={"results": [{"id": "ACC_77812", "slug": "northwind"}]}),
         call("POST", "workspaces/northwind/archive", body={}, obs={"ok": True})],
        ["northwind"]),
    # LOW: 2-character values given in the instruction are never slotted (documented: "too short to tell")
    "two_character_values_from_instruction": (
        "Move deal D7 to stage QA for region EU.",
        [call("POST", "deals/D7/move", body={"stage": "QA", "region": "EU"}, obs={"ok": True})],
        ["QA", "EU"]),
    # unquoted lower-case instance words of an error message survive in the pitfall
    "instance_words_in_error_message": (
        f"Create a follow-up task for {_P['name']}.",
        [lookup(_P), call("POST", "tasks", body={"contact": _P["contact"]}, ok=False, obs={"error": {
            "code": 422, "message": "contact whitfield of northwind (C_90412) has no owner Dana"}}), task_ok(_P)],
        ["whitfield", "northwind"]),
}


@pytest.mark.parametrize("case", sorted(LEAKS))
def test_defect_instance_values_leak_into_stored_reusable_experience(tmp_path, case):
    """MEDIUM. Each case is a full-score synthetic episode whose experience is *stored* (the hygiene gate passes: it
    only looks at the one-line brief) with a task-specific value in its reusable part / rendering."""
    instr, calls, needles = LEAKS[case]
    h = Harness(tmp_path)
    h.run(raw(1, instr, calls, 1.0))
    text = _stored_text(h)
    leaked = [n for n in needles if re.search(r"(?<![A-Za-z])" + re.escape(n) + r"(?![A-Za-z])", text)]
    assert not leaked, f"{case}: {len(leaked)} instance value(s) present in the stored experience"


def test_ok_emails_ids_dates_and_numbers_are_slotted(tmp_path):
    p = PEOPLE["a"]
    h = Harness(tmp_path)
    h.run(raw(1, f"Text {p['name']} ({p['email']}) at +1 (415) 555-0199 about the $12,400.50 invoice INV-2026-0042 "
                 f"on account {p['account']} due {p['due']}.",
              [lookup(p), account(p),
               call("POST", "sms", body={"to": "+14155550199", "contact_id": p["contact"], "owner": p["owner"],
                                         "text": f"Hi {p['name']}, invoice INV-2026-0042 of $12,400.50 is due {p['due']}",
                                         "amount": 12400.5, "due": p["due"], "cc": p["email"]}, obs={"id": "SMS_1"})], 1.0))
    text = _stored_text(h)
    for needle in (p["email"], p["contact"], p["account"], p["owner"], p["due"], "555-0199", "4155550199", "12,400",
                   "12400", "INV-2026", "Whitfield", "Dana", "northwind"):
        assert needle not in text, needle


def test_ok_slot_sources_point_at_the_step_that_produced_the_value(tmp_path):
    h = Harness(tmp_path)
    h.run(ep_task(1, "a"))
    (e,) = h.exps()
    p = e.payload
    writes = [s for s in p["pattern"] if s["role"] == "write"]
    assert len(writes) == 1 and writes[0]["args"]["body"]["priority"] == "HIGH"  # documented enum kept as constant
    slot = writes[0]["args"]["body"]["contact_id"][1:-1]
    src = p["slots"][slot]["from"]
    assert p["pattern"][src["step"]]["role"] == "read" and src["field"] == "results[].id"
    assert slot in p["pattern"][src["step"]]["yields"]
    due = writes[0]["args"]["body"]["due"][1:-1]
    assert p["slots"][due]["from"] == "instruction"
