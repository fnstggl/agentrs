"""SWM3 learner variant: instruction selection, lean material with source excerpts, and the text-source picker."""
from swm2.core.system import SWMConfig, _text_sources
from swm2.learner import levels


def test_variant_selects_instructions_and_rejects_unknown():
    assert levels.L2_VARIANTS["default"] is None and "AUTOMATICALLY" in levels.L2_VARIANTS["swm3"]
    assert SWMConfig().l2_variant == "default"
    try:
        levels.PostTaskLearner(None, variant="nope")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown variant accepted")
    for ph in ("{example}", "{max_writes}"):
        assert ph in levels.L2_INSTRUCTIONS_SWM3


def test_text_sources_are_reads_before_the_first_write_only():
    long = "policy text " * 60
    trs = [{"action": "api_search", "args": {"query": "x"}, "ok": True, "observation": long},
           {"action": "api_fetch", "args": {"method": "GET", "url": "a"}, "ok": True, "observation": "short"},
           {"action": "api_fetch", "args": {"method": "GET", "url": "b"}, "ok": True, "observation": long},
           {"action": "api_fetch", "args": {"method": "GET", "url": "c"}, "ok": False, "observation": long},
           {"action": "api_fetch", "args": {"method": "POST", "url": "w"}, "ok": True, "observation": long},
           {"action": "api_fetch", "args": {"method": "GET", "url": "late"}, "ok": True, "observation": long}]
    got = _text_sources(trs)
    assert [g["args"]["url"] for g in got] == ["b"]


def test_lean_material_shows_sources_and_drops_mechanism_directives(tmp_path):
    from swm2.knowledge import Repository
    from swm2.wm.model import WorldModel
    repo = Repository.init(tmp_path / "k")
    view = levels.EpisodeView(episode="toy:ep1", task_id="ep1", instruction="do it", transitions=[], notes=[],
                              final="done", feedback={"id": "f1", "success": True, "score": 1.0, "text": ""},
                              surprises=[{"id": "s", "transition_id": "t", "target": "status", "score": 3}],
                              scope="toy", actions=[], sources=[{"action": "api_fetch", "args": {"url": "b"},
                                                                  "obs": "THE POLICY " * 20}])
    wm = WorldModel()
    lean = levels.build_material(view, repo, wm, t=1, lean=True)
    full = levels.build_material(view, repo, wm, t=1)
    assert "Sources the agent read" in lean and "THE POLICY" in lean and "World-model surprises" not in lean
    assert "Sources the agent read" not in full and "World-model surprises" in full
