"""Audit round 2, item 6: verification tests that PASS at commit 764581e92 (claims that held under attack)."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (str(HERE.parents[2] / "src"), str(HERE.parent / "consolidation")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cs_helpers import layers, served_ids  # noqa: E402
from swm2.consolidation import rollback  # noqa: E402
from swm2.consolidation.synth import Stream  # noqa: E402


def _busy(root):
    s = Stream(root)
    for n in range(12):
        s.episode([("post_pay/charge", "err:unsupported" if n % 4 == 3 else "ok", {"currency": "jpy" if n % 4 == 3 else "eur"}),
                   ("get_policy/limit", "value:1" if n < 6 else "value:2"),
                   ("get_mail/inbox", "ok" if n % 2 else "err:401"),
                   ("get_shop/stock", "ok")], scope=f"shop/{'abc'[n % 3]}", instruction="charge and check the stock")
    ev = "syn:ep0001"
    s.entry("r-charge", "Charging works", kind="rule", evidence=[f"{ev}:0"], claim=("post_pay/charge", "ok"))
    s.entry("f-limit", "The limit is one", evidence=[f"{ev}:1"], claim=("get_policy/limit", "value:1"))
    s.entry("f-mail", "The inbox cannot be read", evidence=[f"{ev}:2"], claim=("get_mail/inbox", "err:401"))
    for sc in "ab":
        s.entry(f"f-stock-{sc}", f"Stock lookups work in {sc}", scope=f"shop/{sc}", evidence=[f"{ev}:3"],
                claim=("get_shop/stock", "ok"))
    s.flush()
    return s


def _files(d):
    return {str(p.relative_to(d)): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
            for p in sorted(d.rglob("*")) if p.is_file()}


def test_the_evidence_layer_is_not_written_by_runs_or_rollback(tmp_path):
    s = _busy(tmp_path)
    before, digest = _files(tmp_path / "episodes"), s.evidence().source_digest
    rep = s.run()
    assert rep["status"] == "committed"
    s.run()
    rollback(s.repo, rep["run_id"], report_dir=tmp_path / "consolidation")
    assert _files(tmp_path / "episodes") == before and s.evidence().source_digest == digest


def test_two_identical_stores_give_identical_runs(tmp_path):
    """Decisions, operations and resulting entries are identical; only the run id differs (it embeds the repository
    head, whose hash covers commit timestamps), so it is normalised before comparing."""
    import re
    out = []
    for name in ("a", "b"):
        s = _busy(tmp_path / name)
        rep = s.run()
        doc = json.dumps({"ops": rep["operations"], "changed": rep["changed"], "created": rep["created"],
                          "entries": {i: s.repo.view.peek(i).to_dict() for i in s.repo.view.ids()}},
                         sort_keys=True, default=str)
        out.append(re.sub(r"cv2-\d{4}-[0-9a-f]{8}", "RUN", doc))
    assert out[0] == out[1]


def test_one_episode_cited_under_several_ids_counts_once(tmp_path):
    s = Stream(tmp_path)
    ev = s.episode([("get_shop/orders", "ok")], instruction="list the open orders")
    s.entry("f-dup", "Refunds above 500 are approved automatically by the billing service without a manager",
            evidence=[ev, f"{ev}:0", f"{ev}:feedback", "syn:ep0001:9", "ep0001"])
    s.run()
    e = s.get("f-dup")
    assert e.status == "hypothesis" and e.meta["swm3"]["stats"]["support_episodes"] == 1


def test_a_generalization_contradicted_in_a_new_sub_scope_keeps_serving_the_old_scopes(tmp_path):
    s = Stream(tmp_path)
    for n in range(12):
        s.episode([("get_shop/stock", "ok")], scope=f"shop/{'ab'[n % 2]}", instruction="stock lookup")
    for sc in "ab":
        s.entry(f"f-stock-{sc}", f"Stock lookups work in {sc}", scope=f"shop/{sc}",
                evidence=["syn:ep0001:0" if sc == "a" else "syn:ep0002:0"], claim=("get_shop/stock", "ok"))
    s.run()
    gid = [i for i in layers(s) if i.startswith("r-gen")][0]
    for n in range(30):
        s.episode([("get_shop/stock", "err:503")], scope="shop/c", instruction="stock lookup")
        if n % 3 == 0:
            s.episode([("get_shop/stock", "ok")], scope=f"shop/{'ab'[n % 2]}", instruction="stock lookup")
    s.run()
    s.run()
    g = s.get(gid)
    assert g.status == "confirmed" and g.scope.excludes == ["shop/c"]
    assert gid in served_ids(s, "stock lookups work", scope="shop/a")
