"""Environment families beyond ServiceLab for one persistent learner (CAM Reuse). The hidden mechanics are CAM Live's
own (imported unchanged); only the text-and-tools interface is CAM Reuse's.

* ``workshop`` (CAM Live HMX, ``cam_live.eval.workshop.mechanics``): five stations x four recipes, each combination
  with a hidden Poisson yield and jam probability. Objective: produce at least a target number of units within the
  run budget. Probabilistic, nonlinear; the useful knowledge is a distribution, not a list of facts; exploration vs
  exploitation. Verified progress = growth of min(total, target) / target.
* ``mech`` (CAM Live MECH, ``cam_live.eval.openended.mechanism``): a hidden smooth function f(x, y) (one of three
  undisclosed forms with hidden constants). Tools: ``measure(x, y)`` (an experiment), ``fit(form)`` (least squares of
  the parameters p0..p4 of a hypothesised form on the measurements so far - an instrument), ``submit(expression)``
  (the verifier scores R^2 on 200 held-out points; achieved at R^2 >= 0.9, CAM Live's threshold). Scientific
  discovery in miniature: hypotheses are functional forms, experiments are measurements.
* ``servicelab`` adapter: the ServiceLab episode through the same interface (for mixed-family training).

Expressions are parsed by a whitelist AST evaluator (numbers, x, y, p0..p4, + - * / **, unary minus, sin cos tan
exp log sqrt abs tanh, pi, e); nothing is ``eval``-ed.
"""
from __future__ import annotations

import ast
import math
import random
from typing import Any, Dict, List, Optional

import numpy as np

import cam_reuse  # noqa: F401
from cam_live.eval.openended import mechanism as _cam_mechanism
from cam_live.eval.workshop import RECIPES, STATIONS, _poisson, expected_units, mechanics

from .textenv import StepOut, TextTask, tool

# ---------------------------------------------------------------------------------------------- workshop


class WorkshopTask(TextTask):
    family = "workshop"

    def __init__(self, seed: int, budget: int = 12, target_frac: float = 0.45, episode: int = 0):
        super().__init__()
        self.seed, self.budget = int(seed), int(budget)
        self.mech = mechanics(self.seed)
        self.rng = random.Random(f"workshop-noise:{seed}:{episode}")
        self.oracle = max(expected_units(m) for m in self.mech.values())
        self.target = max(4, int(round(target_frac * self.oracle * self.budget)))
        self.total = 0.0
        self.env_id = f"workshop:s{seed}"
        self.objective = (f"Produce at least {self.target} units in total in the workshop within {self.budget} "
                          f"actions. The workshop has stations {', '.join(STATIONS)} and recipes "
                          f"{', '.join(RECIPES)}; how many units a station produces with a recipe is not documented.")
        self.tools = [
            tool("run", "Run one station with one recipe; reports the units it produced.",
                 {"station": {"type": "string", "enum": list(STATIONS)},
                  "recipe": {"type": "string", "enum": list(RECIPES)}}, ["station", "recipe"]),
            tool("inspect", "Read a station's gauges.", {"station": {"type": "string", "enum": list(STATIONS)}},
                 ["station"]),
            tool("ledger", "Read the number of units produced so far.", {}, []),
        ]

    def initial_obs(self) -> str:
        return f"units produced so far: 0; target: {self.target}"

    def _act(self, name, a):
        if name == "ledger":
            return StepOut(f"units produced so far: {self.total:g} of {self.target}", failure_class="info",
                           action_text="ledger()")
        st, rc = str(a.get("station", "")), str(a.get("recipe", ""))
        if name == "inspect":
            if st not in STATIONS:
                return StepOut(f"invalid action: unknown station {st!r}; nothing changed", failure_class="invalid",
                               action_text=f"inspect({st})", info={"invalid": "unknown_arg"})
            r = random.Random(f"gauge:{self.seed}:{st}:{self.t}")
            return StepOut(f"station {st} gauges: temperature {r.uniform(18, 30):.1f} C, hours {r.randrange(100, 900)}",
                           failure_class="info", action_text=f"inspect({st})")
        if st not in STATIONS or rc not in RECIPES:
            return StepOut(f"invalid action: station must be one of {', '.join(STATIONS)} and recipe one of "
                           f"{', '.join(RECIPES)}; nothing changed", failure_class="invalid",
                           action_text=f"run({st},{rc})", info={"invalid": "unknown_arg"})
        m = self.mech[(st, rc)]
        before = min(self.total, self.target) / self.target
        if self.rng.random() < m["jam"]:
            units, text, fc = 0.0, f"station {st} jammed with recipe {rc}; no units", "failed"
        else:
            units = float(_poisson(self.rng, m["lam"]))
            text, fc = f"station {st} with recipe {rc} produced {units:g} units", "none"
        self.total += units
        after = min(self.total, self.target) / self.target
        ach = self.total >= self.target
        text += f". units produced so far: {self.total:g} of {self.target}" + (". target reached" if ach else "")
        return StepOut(text, reward=after - before, achieved=ach, failure_class=fc, action_text=f"run({st},{rc})",
                       info={"expected": expected_units(m), "oracle": self.oracle})


# ---------------------------------------------------------------------------------------------- mech

_FUNCS = {"sin": np.sin, "cos": np.cos, "tan": np.tan, "exp": np.exp, "log": np.log, "sqrt": np.sqrt,
          "abs": np.abs, "tanh": np.tanh}
_CONST = {"pi": math.pi, "e": math.e}


class ExprError(ValueError):
    pass


def safe_eval(expr: str, env: Dict[str, Any]):
    """Vectorised evaluation of a whitelisted arithmetic expression (no Python eval)."""
    expr = str(expr).strip().replace("^", "**")
    if not expr or len(expr) > 240:
        raise ExprError("expression empty or too long")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise ExprError(f"cannot parse expression: {e.msg}")

    def ev(n, depth=0):
        if depth > 40:
            raise ExprError("expression too deep")
        if isinstance(n, ast.Expression):
            return ev(n.body, depth + 1)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.Name):
            if n.id in env:
                return env[n.id]
            if n.id in _CONST:
                return _CONST[n.id]
            raise ExprError(f"unknown name {n.id!r}")
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = ev(n.operand, depth + 1)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            l, r = ev(n.left, depth + 1), ev(n.right, depth + 1)
            if isinstance(n.op, ast.Pow):
                if np.ndim(r) == 0 and abs(float(r)) > 6:
                    raise ExprError("exponent too large")
                with np.errstate(all="ignore"):
                    return np.power(l, r)
            with np.errstate(all="ignore"):
                return {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply,
                        ast.Div: np.divide}[type(n.op)](l, r)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and len(n.args) == 1 \
                and not n.keywords:
            with np.errstate(all="ignore"):
                return _FUNCS[n.func.id](ev(n.args[0], depth + 1))
        raise ExprError(f"unsupported syntax: {type(n).__name__}")
    return ev(tree)


def _r2(pred, y) -> float:
    pred = np.broadcast_to(np.asarray(pred, dtype=float), y.shape)
    if not np.all(np.isfinite(pred)):
        return -1.0
    ss = float(np.sum((y - y.mean()) ** 2)) or 1e-12
    return 1.0 - float(np.sum((y - pred) ** 2)) / ss


class MechTask(TextTask):
    family = "mech"

    def __init__(self, seed: int, budget: int = 14, episode: int = 0):
        super().__init__()
        self.seed, self.budget = int(seed), int(budget)
        self.f = _cam_mechanism(self.seed)
        r = np.random.default_rng(10_000 + self.seed)
        self.hx, self.hy = r.uniform(-3, 3, 200), r.uniform(-3, 3, 200)
        self.hz = np.array([self.f(a, b) for a, b in zip(self.hx, self.hy)])
        self.meas: List[tuple] = []
        self.best = 0.0
        self.env_id = f"mech:s{seed}"
        self.objective = ("A hidden mechanism maps two inputs x and y (each in [-3, 3]) to a value. Find a formula "
                          "for it: submit an expression in x and y whose predictions on held-out inputs reach "
                          f"R^2 >= 0.9, within {self.budget} actions. You can measure the mechanism at chosen "
                          "inputs and fit the parameters p0..p4 of a hypothesised form to your measurements.")
        self.tools = [
            tool("measure", "Measure the mechanism's value at inputs x, y (each in [-3, 3]).",
                 {"x": {"type": "number"}, "y": {"type": "number"}}, ["x", "y"]),
            tool("fit", "Least-squares fit of the parameters p0..p4 of a form in x, y (e.g. 'p0*x + p1*sin(p2*y)') "
                 "to all measurements so far; reports the fitted parameters and R^2 on the measurements.",
                 {"form": {"type": "string"}}, ["form"]),
            tool("submit", "Submit a formula in x and y (numbers, + - * / **, sin cos tan exp log sqrt abs tanh, "
                 "pi, e); the verifier reports its R^2 on held-out inputs.", {"expression": {"type": "string"}},
                 ["expression"]),
        ]

    def initial_obs(self) -> str:
        return "no measurements yet"

    def _act(self, name, a):
        if name == "measure":
            try:
                x, y = float(a.get("x")), float(a.get("y"))
                if not (-3 <= x <= 3 and -3 <= y <= 3):
                    raise ValueError
            except (TypeError, ValueError):
                return StepOut("invalid action: x and y must be numbers in [-3, 3]; nothing changed",
                               failure_class="invalid", action_text="measure(?)", info={"invalid": "bad_args"})
            v = float(self.f(x, y))
            self.meas.append((x, y, v))
            return StepOut(f"measured value at x={x:g}, y={y:g}: {v:.4f} ({len(self.meas)} measurements)",
                           failure_class="info", action_text=f"measure({x:g},{y:g})")
        if name == "fit":
            form = str(a.get("form", ""))
            if len(self.meas) < 2:
                return StepOut("fit failed: at least 2 measurements are needed", failure_class="failed",
                               action_text=f"fit({form})")
            X = np.array(self.meas)
            try:
                from scipy.optimize import least_squares
                names = [f"p{k}" for k in range(5) if f"p{k}" in form]

                def resid(p):
                    env = {"x": X[:, 0], "y": X[:, 1], **{n: p[k] for k, n in enumerate(names)}}
                    v = np.broadcast_to(np.asarray(safe_eval(form, env), dtype=float), X[:, 2].shape)
                    return np.nan_to_num(v - X[:, 2], nan=1e6, posinf=1e6, neginf=-1e6)
                safe_eval(form, {"x": X[:, 0], "y": X[:, 1], **{n: 1.0 for n in names}})
                p = least_squares(resid, np.ones(len(names)), max_nfev=2000).x if names else np.zeros(0)
                env = {"x": X[:, 0], "y": X[:, 1], **{n: p[k] for k, n in enumerate(names)}}
                r2 = _r2(safe_eval(form, env), X[:, 2])
            except ExprError as e:
                return StepOut(f"fit failed: {e}", failure_class="failed", action_text=f"fit({form})")
            ps = ", ".join(f"{n}={v:.4g}" for n, v in zip(names, p))
            return StepOut(f"fitted {form}: {ps or 'no parameters'}; R^2 on {len(self.meas)} measurements: {r2:.3f}",
                           failure_class="info", action_text=f"fit({form})")
        expr = str(a.get("expression", ""))
        try:
            r2 = _r2(safe_eval(expr, {"x": self.hx, "y": self.hy}), self.hz)
        except ExprError as e:
            return StepOut(f"submission rejected: {e}", failure_class="failed", action_text=f"submit({expr})")
        before = self.best
        self.best = max(self.best, min(1.0, max(0.0, r2)) / 0.9 if r2 < 0.9 else 1.0)
        ach = r2 >= 0.9
        return StepOut(f"verifier: R^2 on held-out inputs = {r2:.3f}" + (" (objective achieved)" if ach else
                                                                        " (needs >= 0.9)"),
                       reward=self.best - before, achieved=ach, failure_class="none" if ach else "failed",
                       action_text=f"submit({expr})", info={"r2": r2})


# ---------------------------------------------------------------------------------------------- servicelab


class ServiceLabText(TextTask):
    family = "servicelab"
    show_budget = False             # ServiceLab observations stay exactly as in every earlier experiment

    def __init__(self, world: int, feature: str, budget: int = 20, **kw):
        super().__init__()
        import lc_items  # type: ignore
        from cam_live.native_format import native_tools
        from .servicelab import ServiceLabTask
        self.inner = ServiceLabTask(world, feature, budget=budget, **kw)
        self.budget = budget
        self.objective, self.env_id = self.inner.objective, f"{self.inner.env_id}:{feature}"
        self.tools = native_tools(lc_items.tools())

    def initial_obs(self) -> str:
        return self.inner.initial_obs()

    def act(self, call):
        idx, why = self.inner.match(call)
        if idx is None:
            r = self.inner.step_invalid(why)
            text = "(invalid)"
        else:
            c = self.inner.candidates()[idx]
            r = self.inner.step(c)
            text = c.text
        self.t, self.done = self.inner.ep.t, self.inner.ep.done
        out = StepOut(r.obs, reward=r.reward, achieved=r.achieved,
                      failure_class="invalid" if idx is None else ("failed" if r.status == "failed" else
                                                                     r.failure_class),
                      action_text=text, info={"invalid": why} if idx is None else {})
        self.history.append((out.action_text, out.obs))
        return out


def make_task(family: str, seed: int, variant: Optional[str] = None, episode: int = 0) -> TextTask:
    if family == "workshop":
        return WorkshopTask(seed, episode=episode)
    if family == "mech":
        return MechTask(seed, episode=episode)
    if family == "servicelab":
        from .servicelab import FEATURES
        return ServiceLabText(seed, variant or FEATURES[seed % len(FEATURES)])
    raise ValueError(family)
