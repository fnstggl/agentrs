"""WS-SK: the skill instrument is evaluator-side (docs/SKILLS.md section 6; WORKSTREAMS_D section 0): no learner-side
package (env, learn, learners) imports crucible6.skills; the instrument never calls a learner's training path;
verification rollouts leave the learner's knowledge state byte-identical and feed it only the v5 observation and
Transition; its stores refuse learner roots."""
import ast
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "crucible6"


def _imports(path: Path) -> set:
    tree = ast.parse(path.read_text())
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level:
                pkg = list(path.relative_to(SRC.parent).with_suffix("").parts[:-1])
                pkg = pkg[:len(pkg) - (node.level - 1)] if node.level > 1 else pkg
                mod = ".".join(pkg + ([mod] if mod else []))
            out.add(mod)
            out |= {f"{mod}.{a.name}" for a in node.names}
    return out


def test_no_learner_side_module_imports_the_skill_instrument():
    bad = []
    for pkg in ("env", "learn", "learners"):
        for f in (SRC / pkg).rglob("*.py"):
            if any(m == "crucible6.skills" or m.startswith("crucible6.skills.") for m in _imports(f)):
                bad.append(str(f.relative_to(SRC)))
    assert not bad, bad


def test_skill_modules_never_call_a_training_path():
    for f in (SRC / "skills").glob("*.py"):
        txt = f.read_text()
        for needle in ("make_pop_train", "train_python", "FusedTrainer", "FusedRunner", "ObjectRunner",
                       "learner.update", "L.update(", "view.update(", "UpdateBudget", "update_pure", "update_ex",
                       "consolidate(", ".discover_skill("):
            assert needle not in txt, (f.name, needle)


def test_rollouts_feed_only_v5_inputs_and_change_no_knowledge():
    from crucible6.discovery import disc_metric as DM
    from crucible6.env.capabilities import Action
    from crucible6.env.experience import Transition
    from crucible6.env.observation import Observation
    from crucible6.learners.hierarchical_adapter import OptionHParams, OptionPPO
    from crucible6.skills import rollout as RO
    ws, _ = DM.family_set("C-fuel", 3, "val")
    cfg = ws.cfg
    hp = OptionHParams(n_steps=8, n_minibatches=2, update_epochs=1, hidden=16, conv_channels=4, vec_hidden=8)
    seen = []

    class Spy(OptionPPO):
        def act(self, o):
            assert type(o) is Observation
            seen.append("act")
            return super().act(o)

        def observe(self, tr):
            assert type(tr) is Transition and isinstance(tr.action_t, Action)
            seen.append("observe")
            return super().observe(tr)

        def update(self, budget=None):
            raise AssertionError("the instrument called update")
    mk = lambda: Spy(cfg, 0, hp=hp)  # noqa: E731
    blob = mk().save_checkpoint()
    pol = RO.LearnerPolicy(mk, blob)
    tr = RO.rollout(cfg, ws, pol, T=12, episodes=1, intervention=RO.SkillSuppress(0, 0))
    assert seen.count("act") == 12 and seen.count("observe") == 12
    assert tr.meta["knowledge_state_unchanged"]
    # the learner saw the EXECUTED action (WAIT where suppressed), never the evaluator's records
    assert tr.suppressed.any() and np.all(tr.executed[tr.suppressed] == 0)


def test_skill_registry_refuses_learner_roots(tmp_path):
    from crucible6.evalx.l2.isolation import IsolationError
    from crucible6.skills.records import SkillRegistry
    learner = tmp_path / "learner"
    learner.mkdir()
    with pytest.raises(IsolationError):
        SkillRegistry(learner / "skills", learner_roots=[learner])
    reg = SkillRegistry(tmp_path / "eval" / "skills", learner_roots=[learner])
    assert (reg.root.stat().st_mode & 0o777) == 0o700 and list(learner.iterdir()) == []
