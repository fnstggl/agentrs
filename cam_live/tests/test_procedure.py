"""Persistent procedural state (cam_live.procedure): plan capture from CAM's own reasoning, stop checks."""
from types import SimpleNamespace

from cam_live.procedure import Procedure, extract_plan, human_check, procedure_block, step_outcome


def test_extract_numbered_plan_from_live_reasoning():
    r = ("Let me plan: 1. Register Reddit account NOW (email verification). 2. Register HN account with username/"
         "password. 3. Build content for the site. 4. Post on Reddit linking the site. Let me be decisive and start "
         "executing. First, gather state in parallel: discord.list_channels, then register accounts.")
    plan = extract_plan(r)
    assert plan[1:] == ["Register Reddit account NOW (email verification).",
                        "Register HN account with username/password.", "Build content for the site.",
                        "Post on Reddit linking the site."]
    assert plan[0].startswith("first the reads CAM decided on: gather state")    # the batch, then the plan


def test_extract_sequence_words_and_nothing_invented():
    assert extract_plan("First, I'll check the access status. Then configure the token. Finally deploy it.") == [
        "I'll check the access status", "configure the token", "deploy it"]
    assert extract_plan("Let me read the inbox again.") == []


def test_step_outcome_stops_on_failure_and_human_verification():
    ok = SimpleNamespace(status="ok", failure_class=None, observations=[SimpleNamespace(text="form submitted")],
                         failure_detail="")
    assert step_outcome(ok)["stop"] is None
    cap = SimpleNamespace(status="ok", failure_class=None,
                          observations=[SimpleNamespace(text="Please verify you are human")], failure_detail="")
    assert "human verification" in step_outcome(cap)["stop"]
    bad = SimpleNamespace(status="failed", failure_class="invalid_arguments", observations=[], failure_detail="x")
    assert "failed" in step_outcome(bad)["stop"]
    assert human_check("solve the CAPTCHA") == "captcha"


def test_block_states_plan_and_next_step():
    p = Procedure(["open the sign-up page", "fill the form", "submit"], 7, "browser.navigate",
                  [{"op": "browser.fill", "status": "ok", "obs": "e-mail filled"}])
    b = procedure_block(p)
    assert "declared at its decision 7" in b and "NEXT unfinished step" in b and "browser.fill: ok" in b


# ------------------------------------------------------------------------------------------------ agent hooks (safety)
import inspect  # noqa: E402

from cam_live import procedure as _procmod  # noqa: E402
from cam_live.agent import CamLiveAgent  # noqa: E402
from cam_live.procedure import ProcConfig  # noqa: E402


class _Report:
    def __init__(self):
        self.rows = []

    def add(self, operation, failure_class, detail, **kw):
        self.rows.append((operation, failure_class, detail))
        return {"new": True}


class _Stub:
    _proc_end = CamLiveAgent._proc_end
    _proc_ready = CamLiveAgent._proc_ready
    _proc_after_result = CamLiveAgent._proc_after_result
    _proc_after_select = CamLiveAgent._proc_after_select
    _proc_strategy = CamLiveAgent._proc_strategy

    def __init__(self):
        self.proc_cfg = ProcConfig(enabled=True)
        self.proc, self._proc_mode, self._proc_ended, self.proc_counts = None, "", "", {}
        self.blocks, self.n_decisions, self.ms = {}, 5, None
        self.task = SimpleNamespace(objective_id="o1")
        self.operator_report = _Report()
        self.proposer = SimpleNamespace(last_action_sample={})

    def set_digest_block(self, name, block, max_chars=600):
        self.blocks[name] = block


def _decision(op="browser.navigate"):
    return SimpleNamespace(chosen=SimpleNamespace(operation=op, action_id="a1"), diagnostics={}, objective_id="o1")


def _declare(a):
    d = _decision()
    a._proc_after_select(d, {"thinking": ["Plan: 1. open the join page. 2. fill the form. 3. submit it."]})
    a._proc_after_result(d, SimpleNamespace(status="ok", failure_class=None, failure_detail="",
                                            observations=[SimpleNamespace(text="page loaded")]))
    return d


def test_agent_captures_declared_plan_and_carries_it():
    a = _Stub()
    d = _declare(a)
    assert d.diagnostics["procedure"]["mode"] == "declared" and a.proc is not None
    assert a._proc_ready() and "NEXT unfinished step" in a.blocks["procedure"]


def test_human_verification_returns_control_and_reports():
    a = _Stub()
    _declare(a)
    a._proc_ready()
    a._proc_mode = "carried"
    d = _decision("browser.click")
    a._proc_after_select(d, {})
    a._proc_after_result(d, SimpleNamespace(status="ok", failure_class=None, failure_detail="",
                                            observations=[SimpleNamespace(text="Please complete the CAPTCHA")]))
    assert a.proc is None and "human verification" in a._proc_ended
    assert a.operator_report.rows and a.operator_report.rows[0][1] == "human_verification"
    assert "ended" in a.blocks["procedure"]


def test_denied_step_returns_control():
    a = _Stub()
    _declare(a)
    a._proc_ready()
    a._proc_mode = "carried"
    d = _decision("browser.fill")
    a._proc_after_select(d, {})
    a._proc_after_result(d, SimpleNamespace(status="denied", failure_class="missing_permission", failure_detail="",
                                            observations=[]))
    assert a.proc is None and "denied" in a._proc_ended


def test_new_objective_and_step_bound_end_the_procedure():
    a = _Stub()
    _declare(a)
    a.task = SimpleNamespace(objective_id="o2")
    assert not a._proc_ready() and a.proc is None
    b = _Stub()
    _declare(b)
    b.proc.done = [{"op": "x", "status": "ok"}] * b.proc_cfg.max_steps
    assert not b._proc_ready() and "bound" in b._proc_ended


def test_mechanism_is_not_site_specific():
    src = inspect.getsource(_procmod).lower()
    for s in ("reddit", "lanternboard", "discord", "http://", "https://", "hacker news", "127.0.0.1"):
        assert s not in src


def test_framed_plan_wins_over_a_later_read_batch_and_considerations_are_no_plan():
    r = ("Let me plan:\n1. Register on the board.\n2. Publish the post.\n3. Check it is visible.\n\nFirst batch of "
         "reads:\n- discord.list_channels\n- discord.get_guild_stats\n")
    plan = extract_plan(r)
    assert plan[0].startswith("first the reads") and "discord.list_channels" in plan[0]
    assert plan[1:] == ["Register on the board.", "Publish the post.", "Check it is visible."]
    assert extract_plan("Why this niche:\n1. Large, active audience.\n2. Tools are evergreen.\n3. Developers join "
                        "communities for help.") == []


def test_page_error_text_returns_control():
    from cam_live.procedure import error_text
    r = SimpleNamespace(status="ok", failure_class=None, failure_detail="",
                        observations=[SimpleNamespace(text="Join. The two passphrases must match and have 8 characters.")])
    assert "page reported a problem" in step_outcome(r)["stop"]
    assert step_outcome(r, check_errors=False)["stop"] is None
    assert error_text("Welcome, cam! Your account is ready.") is None


# ------------------------------------------------------------------------------------------------ subgoal focus (SG)
from cam_live.procedure import SGConfig, extract_subgoal, focused_objective  # noqa: E402


class _SGStub(_Stub):
    _sg_end = CamLiveAgent._sg_end
    _sg_ready = CamLiveAgent._sg_ready
    _sg_after_select = CamLiveAgent._sg_after_select
    _sg_after_result = CamLiveAgent._sg_after_result

    def __init__(self):
        super().__init__()
        self.sg_cfg = SGConfig(enabled=True)
        self.sg, self._sg_mode, self._sg_goal, self._sg_end_after = None, "", None, ""
        self.clock = SimpleNamespace(now=lambda: 100.0)
        self.digest_blocks = {}

    def set_digest_block(self, name, block, max_chars=600):
        if block is None:
            self.digest_blocks.pop(name, None)
        else:
            self.digest_blocks[name] = (block, max_chars)


def _ok(text="ok"):
    return SimpleNamespace(status="ok", failure_class=None, failure_detail="",
                           observations=[SimpleNamespace(text=text)])


def test_subgoal_is_cams_own_intermediate_objective():
    r = ("Let me plan: 1. Register an account on the board NOW. 2. Publish an introduction. 3. Check it. "
         "First, gather state: discord.list_channels, then register.")
    assert extract_subgoal(r) == "Register an account on the board NOW."
    assert extract_subgoal("Let me read the inbox again.") is None
    assert "SUBGOAL_DONE" in focused_objective(SimpleNamespace(text="Register"), "Grow a community. More text.")


def test_sg_declared_then_focused_and_ends_on_cams_marker():
    a = _SGStub()
    d = _decision()
    a._sg_after_select(d, {"thinking": ["Now I will register on the board with my handle."]})
    a._sg_after_result(d, _ok())
    assert a.sg is not None and d.diagnostics["subgoal"]["mode"] == "declared"
    assert a._sg_ready()
    a._sg_mode = "focused"
    d2 = _decision("browser.fill")
    a._sg_after_select(d2, {"thinking": ["The account exists now. SUBGOAL_DONE"]})
    a._sg_after_result(d2, _ok())
    assert not a._sg_ready() and a.sg is None and "subgoal_ended" in a.digest_blocks


def test_sg_failure_and_human_verification_return_control():
    a = _SGStub()
    d = _decision()
    a._sg_after_select(d, {"thinking": ["Now I'll publish the post."]})
    a._sg_after_result(d, _ok("Please verify you are human"))
    assert a.sg is None and a.operator_report.rows[0][1] == "human_verification"
    b = _SGStub()
    d = _decision()
    b._sg_after_select(d, {"thinking": ["Now I'll publish the post."]})
    b._sg_after_result(d, SimpleNamespace(status="denied", failure_class="missing_permission", failure_detail="",
                                          observations=[]))
    assert b.sg is None


def test_persistent_focus_survives_soft_problems_and_ends_on_marker():
    a = _SGStub()
    a.sg_cfg = SGConfig(enabled=True, persist=True)
    d = _decision()
    a._sg_after_select(d, {"thinking": ["Now I will register on the board."]})
    a._sg_after_result(d, _ok("Join. The two passphrases must match."))          # soft: stays focused
    assert a.sg is not None and a.sg.done[-1].get("problem")
    a._sg_after_result(d, SimpleNamespace(status="failed", failure_class="stale_observation", failure_detail="",
                                          observations=[]))                    # soft: stays focused
    assert a.sg is not None
    a.sg.done = a.sg.done[:2]
    a.n_decisions = 6
    assert a._sg_ready()                                                       # beyond 10 steps' default bound too
    a._sg_mode = "focused"
    d2 = _decision("browser.click")
    a._sg_after_select(d2, {"thinking": ["Account created. SUBGOAL_DONE"]})
    a._sg_after_result(d2, _ok())
    assert not a._sg_ready() and a.sg is None and a.sg_log[-1]["reason"].startswith("CAM declared")
    b = _SGStub()
    b.sg_cfg = SGConfig(enabled=True, persist=True)
    d = _decision()
    b._sg_after_select(d, {"thinking": ["Now I will register on the board."]})
    b._sg_after_result(d, SimpleNamespace(status="denied", failure_class="missing_permission", failure_detail="",
                                          observations=[]))                    # hard: ends
    assert b.sg is None
