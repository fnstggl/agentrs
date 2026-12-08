"""Page bodies for every view of DIRECTIVE Part 5 §31. Static text here must not contain measured numbers: every
number goes through ``ctx.num`` / ``ctx.chart`` / ``ctx.const`` (see html.py)."""
from __future__ import annotations

import re

from . import metrics as M
from . import svg
from .adapters.families import CATEGORIES
from .html import esc

FIELDS = {
    "acc_final": ("final mean score", "auto", "high"),
    "learning_acc": ("just-trained score (mean)", "auto", "high"),
    "late_learning_acc": ("just-trained score, late tasks", "auto", "high"),
    "F_mean_final": ("mean forgetting, final", "auto", "low"),
    "F_max_final": ("worst-task forgetting, final", "auto", "low"),
    "F_max_transient": ("worst forgetting at any time", "auto", "low"),
    "n_reg_final": ("regressed tasks, final row", "auto", "low"),
    "n_params_total": ("parameters (total)", "auto", "low"),
    "n_params_active": ("parameters (active)", "auto", "low"),
    "persistent_bytes": ("persistent state", "bytes", "low"),
    "train_flops": ("training FLOPs (source estimate)", "sci", "low"),
    "wall_s": ("wall-clock seconds", "auto", "low"),
    "transfer_final": ("held-out / transfer score, final", "auto", "high"),
}

STAT_LABEL = {"F_mean": "mean forgetting", "F_max": "worst-task forgetting", "F_p95": "p95 forgetting",
              "cohort_acc": "oldest-cohort score", "acc": "mean score over learned tasks"}


def r_exps(coll):
    return [e for e in coll.experiments.values() if e.runs]


def cid(*parts) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", "-".join(str(p) for p in parts))


def _man_json(e):
    return f"experiments/{e.id[3:]}/manifest.json" if e.kind == "protocol-v1" else None


def etitle(ctx, e):
    """Legacy titles are observatory text; PROTOCOL v1 titles are copied from the manifest (source label)."""
    mj = _man_json(e)
    return ctx.lbl(e.title, mj) if mj and mj in ctx.coll.reg.srcs else esc(e.title)


def equestion(ctx, e, n=None):
    q = e.question if n is None else e.question[:n]
    mj = _man_json(e)
    return ctx.lbl(q, mj) if mj and mj in ctx.coll.reg.srcs else esc(q)


def exp_link(ctx, e, text=None):
    return f'<a href="{ctx.site_url("exp/" + e.slug + ".html")}">{esc(text or e.id)}</a>'


def first_run(e, learner):
    for r in e.runs:
        if r.learner == learner:
            return r
    return None


def learner_cell(ctx, run):
    s = ctx.lbl(run.learner, run.src.path)
    if run.privileged:
        s += f' <span class="priv" title="privileged information: {esc(run.privileged)}">⚑</span>'
    return s


def has_field(ctx, e, field):
    return any(ctx.val("learner_stat", exp=e.id, learner=l, field=field, stat="mean") is not None for l in e.learners())


def mean_ci_cell(ctx, e, learner, field, kind="auto"):
    a = dict(exp=e.id, learner=learner, field=field)
    if ctx.val("learner_stat", stat="mean", **a) is None:
        return '<td class="r unk">n/a</td>'
    s = ctx.num("learner_stat", fmt=kind, stat="mean", **a)
    if ctx.val("learner_stat", stat="lo", **a) is not None:
        s += (f' <small class="unk">[{ctx.num("learner_stat", fmt=kind, stat="lo", **a)}, '
              f'{ctx.num("learner_stat", fmt=kind, stat="hi", **a)}]</small>')
    return f'<td class="r">{s}</td>'


def final_table(ctx, e, fields=None):
    fields = fields or ["acc_final", "learning_acc", "F_mean_final", "F_max_final", "F_max_transient", "n_reg_final",
                        "n_params_total", "persistent_bytes", "train_flops", "transfer_final"]
    have = [f for f in fields if has_field(ctx, e, f)]
    head = "".join(f'<th class="r">{esc(FIELDS[f][0])}</th>' for f in have)
    rows = []
    for l in e.learners():
        r = first_run(e, l)
        cells = "".join(mean_ci_cell(ctx, e, l, f, FIELDS[f][1]) for f in have)
        rows.append(f'<tr><td>{learner_cell(ctx, r)}</td><td>{esc(r.family)}</td>'
                    f'<td class="r">{ctx.num("learner_stat", exp=e.id, learner=l, field="n_final", stat="n")}</td>'
                    f'{cells}</tr>')
    return (f'<div class="tablewrap"><table><thead><tr><th>learner</th><th>category (observatory label)</th>'
            f'<th class="r">seeds</th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
            f'<p class="lead">Cells: seed mean [{ctx.const("95%")} Student-t interval over seeds, when at least two '
            f'seeds exist]. Forgetting = drop below the best earlier score of the same task (PROTOCOL v1 metric C), in '
            f'score units; regression tolerance {ctx.const("0.02")}. ⚑ = privileged information (tooltip). Resource '
            f'fields are copied from the source and are the team\'s own accounting.</p>')


def heat_fig(ctx, run, tips=True):
    e = ctx.coll.experiments[run.exp_id]
    desc = (f'{ctx.lbl(run.learner, run.src.path)}, seed {ctx.lbl(run.seed, run.src.path)} · regression cells '
            f'{ctx.num("run_status_count", run=run.key, status="regression")} (final row '
            f'{ctx.num("run_status_count", run=run.key, status="regression", final_only=True)})')
    return ctx.chart(cid("heat", run.key), "heatmap", lambda d: svg.heatmap_svg(d, label=f"retention {run.learner}", tips=tips),
                     title="R[t,i]", desc=desc, ex=e, run=run.key, tol=e.regress_tol)


def legend(ctx, e):
    desc = ("colour = independently evaluated score of task i after training through time t (one scale per "
            "experiment); regression = forgetting above tolerance " + ctx.const("0.02") + "; not yet learned = task "
            "trained later (legacy runs scored these cells zero-shot; the value stays in the source); not evaluated = "
            "no measurement in the source; intentional revision = cell masked as revised by a PROTOCOL v1 artefact "
            "(legacy sources carry no revision mask, so none can appear)")
    return ctx.chart(cid("legend", e.slug), "heat_range", lambda d: svg.heat_legend_svg(d["lo"], d["hi"], d["metric"]),
                     title="Legend", desc=desc, ex=e, exp=e.id)


def exp_header(ctx, e):
    bits = [f'<b>{exp_link(ctx, e)}</b> · {etitle(ctx, e)} · team {esc(e.team)}']
    if e.metric:
        bits.append(f"score: {esc(e.metric)}")
    if e.score_note:
        bits.append(esc(e.score_note))
    return f'<p>{" · ".join(bits)}</p>'


def line_fig(ctx, chart_id, fn, title, desc, e, x_label, y_label, ylog=False, xlog=False, refs=None, **args):
    return ctx.chart(chart_id, fn, lambda d: svg.line_chart(d["series"], x_label, y_label, ylog=ylog, xlog=xlog,
                                                            refs=(d.get("refs") or []) + (refs or []), label=title),
                     title=title, desc=desc, ex=e, **args)


def dots_fig(ctx, chart_id, fn, title, desc, e, x_label, xlog=False, **args):
    return ctx.chart(chart_id, fn, lambda d: svg.dot_ci_chart(d["rows"], x_label, xlog=xlog, label=title),
                     title=title, desc=desc, ex=e, **args)


# ------------------------------------------------------------------------------------------------------ overview
def overview(ctx):
    c = ctx.coll
    reg_n = ctx.val("n_registered")
    tiles = []

    def tile(label, value_html, sub=""):
        tiles.append(f'<div class="tile"><div class="k2">{esc(label)}</div><div class="v">{value_html}</div>'
                     f'<div class="k2">{sub}</div></div>')

    if reg_n:
        tile("Registered experiments completed (PROTOCOL v1)",
             f'{ctx.num("n_registered", event="completed")} / {ctx.num("n_registered")}', "from experiments/REGISTRY.jsonl")
    else:
        tile("Registered experiments completed (PROTOCOL v1)", '<span class="unk">no data yet</span>',
             "experiments/REGISTRY.jsonl absent — filled by EVAL-HARDEN runner and wave-2 experiments")
    tile("Legacy Round-1 experiment groups ingested", ctx.num("n_experiments", kind="legacy"),
         f'{ctx.num("n_experiments", kind="legacy", with_runs=True)} with retention matrices, '
         f'{ctx.num("n_runs", kind="legacy")} runs')
    if c.repro:
        tile("Independently reproduced claims", f'{ctx.num("n_repro", cls="reproduced")} / {ctx.num("n_repro")}',
             "rows of reviews/repro/*_INDEX.md")
    else:
        tile("Independently reproduced claims", '<span class="unk">no data yet</span>',
             "no reviews/repro/*_INDEX.md yet — filled by REPRO-1 / REPRO-2")
    tile("Current candidate architecture", '<span class="planned"><span class="tag">PLANNED — no data</span></span>',
         "no candidate declared in any artefact; Round 3 synthesis + V0–V3 prototypes")
    tile("Longest task stream measured", ctx.num("max_T"), "tasks (largest R matrix width)")
    tile("Evaluated retention cells", ctx.num("n_cells"), "finite R[t,i] entries over all runs")
    tile("Measured regressions in final rows (unverified)", ctx.num("n_reg_final"),
         f'task cells with forgetting above {ctx.const("0.02")}, in {ctx.num("n_reg_final", which="runs")} runs; '
         f'of {ctx.num("n_learned_final")} learned final cells')
    tile("Protected-computation / numerical integrity failures",
         f'{ctx.num("n_checks", passed="false", claimed=True)} / {ctx.num("n_checks", claimed=True)}',
         f'failed checks of claimed or pre-registered guarantees; plus {ctx.num("n_checks", claimed=False)} '
         f'measured-property or ablation checks ({ctx.num("n_checks", claimed=False, passed="false")} not '
         f'bit-identical, not counted as failures) and {ctx.num("n_checks", passed="none")} values without a criterion')
    tile("Resume checkpoints found", ctx.num("n_state_files"),
         "persisted prototype states (legacy); no candidate checkpoint exists")
    tile("Source files read", ctx.num("n_sources_total"),
         f'each hashed (sha256) and mapped to its last commit; {ctx.num("n_sources_total", state="ignored")} are '
         f'excluded by a .gitignore rule (not in the repository), {ctx.num("n_sources_total", state="untracked")} '
         f'not yet committed')

    body = [f'<p class="lead">Every number on these pages is computed by code from raw experiment artefacts and '
            f'carries provenance (hover a number: its derivation and source files are listed in '
            f'<a class="src" href="provenance.json">provenance.json</a>). Legacy Round-1 artefacts were produced '
            f'before the PROTOCOL v1 evaluator existed: they were run by the building team, without a sealed '
            f'evaluator, and are shown as measured but unverified. Nothing here declares catastrophic forgetting '
            f'solved.</p>', f'<div class="tiles">{"".join(tiles)}</div>']

    body.append('<h2>Experiments with retention matrices</h2>')
    rows = []
    for e in r_exps(c):
        rows.append(
            f'<tr><td>{exp_link(ctx, e)}</td><td>{esc(e.team)}</td><td>{etitle(ctx, e)}</td><td>{esc(e.metric)}</td>'
            f'<td class="r">{ctx.num("exp_T", exp=e.id)}</td><td class="r">{ctx.num("n_learners", exp=e.id)}</td>'
            f'<td class="r">{ctx.num("n_seeds", exp=e.id)}</td><td class="r">{ctx.num("n_runs", exp=e.id)}</td>'
            f'<td class="r">{ctx.num("n_reg_final", exp=e.id)}</td>'
            f'<td class="r">{ctx.num("exp_max", exp=e.id, field="n_params_total")}</td>'
            f'<td class="r">{ctx.num("exp_max", fmt="bytes", exp=e.id, field="persistent_bytes")}</td>'
            f'<td class="r">{ctx.num("exp_sum", fmt="sci", exp=e.id, field="train_flops")}</td>'
            f'<td class="r">{ctx.num("exp_sum", exp=e.id, field="wall_s")}</td>'
            f'<td>{esc(e.kind)}{"" if e.kind != "protocol-v1" else " · " + esc(e.status)}</td></tr>')
    body.append('<div class="tablewrap"><table><thead><tr><th>experiment</th><th>team</th><th>title</th><th>score</th>'
                '<th class="r">tasks</th><th class="r">learners</th><th class="r">seeds</th><th class="r">runs</th>'
                '<th class="r">regressed final cells</th><th class="r">max parameters</th>'
                '<th class="r">max persistent state</th><th class="r">training FLOPs (sum)</th>'
                '<th class="r">wall seconds (sum)</th><th>status</th></tr></thead><tbody>'
                + "".join(rows) + '</tbody></table></div>')
    body.append('<p class="lead">Training and evaluation computation are not separated in legacy artefacts; FLOPs are '
                'the teams\' own estimates and wall-clock includes evaluation. Parameters and persistent state are '
                'the largest final values reported by any run of the experiment.</p>')

    pv = [e for e in c.experiments.values() if e.kind == "protocol-v1"]
    if pv:
        body.append('<h2>PROTOCOL v1 experiments (registry and manifests)</h2>')
        rows = []
        for e in pv:
            rows.append(f'<tr><td>{exp_link(ctx, e)}</td><td>{esc(e.team)}</td><td>{esc(e.status)}</td>'
                        f'<td>{ctx.src_link(e.manifest) if e.manifest else "none"}</td>'
                        f'<td class="r">{ctx.num("n_runs", exp=e.id)}</td><td>{equestion(ctx, e, 220)}</td></tr>')
        body.append('<div class="tablewrap"><table><thead><tr><th>experiment</th><th>team</th><th>registry status</th>'
                    '<th>manifest</th><th class="r">completed cells</th><th>question</th></tr></thead><tbody>'
                    + "".join(rows) + '</tbody></table></div>')
    if c.repro:
        body.append('<h2>Independent reproduction index</h2><p class="lead">Rows of reviews/repro/*_INDEX.md, shown '
                    'verbatim; verdict class by the declared keyword rule in observatory/adapters/repro.py.</p>')
        rows = []
        for i, r in enumerate(c.repro):
            cells = "".join(f'<td>{ctx.lbl(x, r["file"])}</td>' for x in r["cells"])
            rows.append(f'<tr><td>{ctx.src_link(r["file"], "index")}</td>{cells}<td>{esc(r["class"])}</td></tr>')
        body.append('<div class="tablewrap"><table><tbody>' + "".join(rows) + '</tbody></table></div>')
    body.append('<h2>Other ingested legacy artefacts (integrity, growth, mechanisms)</h2>')
    rows = []
    for e in c.experiments.values():
        if e.runs or e.kind != "legacy":
            continue
        rows.append(f'<tr><td>{exp_link(ctx, e)}</td><td>{esc(e.team)}</td><td>{etitle(ctx, e)}</td>'
                    f'<td class="r">{ctx.num("n_checks", exp=e.id)}</td>'
                    f'<td class="r">{ctx.num("n_checks", exp=e.id, passed="false")}</td>'
                    f'<td class="r">{ctx.num("n_series", exp=e.id)}</td></tr>')
    body.append('<div class="tablewrap"><table><thead><tr><th>artefact group</th><th>team</th><th>title</th>'
                '<th class="r">integrity checks</th><th class="r">failed</th><th class="r">measured series</th></tr>'
                '</thead><tbody>' + "".join(rows) + '</tbody></table></div>')

    if c.state_files:
        body.append('<h2>Resume checkpoints</h2><p class="lead">Persisted learner states found in legacy prototype '
                    'results (no candidate architecture checkpoint exists yet).</p><ul>')
        for s in c.state_files:
            body.append(f'<li>{ctx.src_link(s.path)} · {ctx.num("state_bytes", fmt="bytes", path=s.path)} · '
                        f'{ctx.commit_link(s)}</li>')
        body.append('</ul>')
    if c.warnings:
        body.append('<h2>Adapter warnings</h2><pre class="src">' + esc("\n".join(c.warnings)) + '</pre>')
    return "".join(body)


# ------------------------------------------------------------------------------------------------------ retention
def retention(ctx):
    body = ['<p class="lead">Complete R[t,i] matrices: horizontal axis = sequential training time (tasks trained), '
            'vertical axis = historical task (oldest at top). Shown here: the highlighted comparators of each '
            'experiment, first seed; every run of every seed is on the experiment page. Hover a cell (small '
            'matrices) for its score and forgetting.</p>']
    for e in r_exps(ctx.coll):
        body.append(f'<h2 id="{esc(e.slug)}">{etitle(ctx, e)}</h2>{exp_header(ctx, e)}')
        body.append(legend(ctx, e))
        sl = _slots(e)
        picks = [first_run(e, l) for l in sl] or [e.runs[0]]
        body.append('<div class="grid3">' + "".join(f'<div class="heatcell">{heat_fig(ctx, r)}</div>' for r in picks)
                    + f'</div><p>{exp_link(ctx, e, "all runs and seeds →")}</p>')
    return "".join(body)


def _slots(e):
    from .derive import slots
    return slots(e)


# ------------------------------------------------------------------------------------------------------ forgetting
def forgetting(ctx):
    body = [f'<p class="lead">Forgetting of task i at time t = best earlier score of task i (including its score right '
            f'after learning, when recorded) minus its current score, floored at zero (PROTOCOL v1 metric C). Curves: '
            f'seed mean with {ctx.const("95%")} t-interval band for the highlighted comparators (direct labels); grey '
            f'= every other learner of the experiment. p95 is drawn only for rows with at least '
            f'{ctx.const(str(M.P95_MIN_TASKS))} learned tasks. Oldest cohort = first {ctx.const("10%")} of tasks. Highlighted '
            f'comparators include fine-tuning, replay and joint training where the experiment ran them.</p>',
            ctx.nodata("Comparison to hard ICL on the same streams",
                       "hard-ICL learners run on the PROTOCOL v1 benchmarks (E-B family) next to replay and joint "
                       "training", "Legacy ICL results (ICL-IMPL E3–E8) exist only on ICL-specific streams and store "
                       "summary rows without retention matrices.")]
    for e in r_exps(ctx.coll):
        body.append(f'<h2 id="{esc(e.slug)}">{etitle(ctx, e)}</h2>{exp_header(ctx, e)}<div class="grid2">')
        for stat in ("F_mean", "F_max", "F_p95", "cohort_acc"):
            if stat == "F_p95" and ctx.val("exp_T", exp=e.id) < M.P95_MIN_TASKS:
                continue
            body.append(line_fig(ctx, cid("forg", e.slug, stat), "forgetting_curves", STAT_LABEL[stat],
                                 "", e, "tasks trained", STAT_LABEL[stat], exp=e.id, stat=stat))
        body.append('</div>')
        body.append(dots_fig(ctx, cid("transient", e.slug), "learner_dots", "Transient worst forgetting",
                             "largest worst-task forgetting at any evaluated time (transient losses that later "
                             "recover are counted)", e, "worst forgetting at any time", exp=e.id,
                             field="F_max_transient"))
    ev = ctx.coll.experiments.get("R1-WORLDS-revision")
    if ev is not None:
        body.append(f'<h2 id="{esc(ev.slug)}">Revision versus forgetting: {etitle(ctx, ev)}</h2>{exp_header(ctx, ev)}'
                    f'<p class="lead">{esc(ev.notes[-1])}</p><div class="grid2">')
        body.append(line_fig(ctx, cid("rev", "current"), "series_lines", "Score on the current regime",
                             "seed mean; tracks the new truth after each silent shift", ev, "tasks",
                             "R² on current dynamics", exp=ev.id, kind="revision.current"))
        body.append(line_fig(ctx, cid("rev", "stable"), "series_lines", "Old tasks, unchanged variables",
                             "seed mean; knowledge that should be retained across shifts", ev, "tasks",
                             "R² on stable variables", exp=ev.id, kind="revision.stable_old"))
        body.append('</div>')
    else:
        body.append(ctx.nodata("Intentional revision", "PROTOCOL v1 runs with valid_until (revision masks)"))
    body.append(ctx.nodata("Retention of rare capabilities",
                           "BENCH E-B generators with capability-frequency labels evaluated by EVAL-HARDEN",
                           "No legacy artefact labels capabilities by frequency."))
    return "".join(body)


# ------------------------------------------------------------------------------------------------------ plasticity
def plasticity(ctx):
    body = ['<p class="lead">Plasticity = ability to learn new tasks late in the stream. New-task learning = score of '
            'each task right after its own training (source field). Adaptation relative to a fresh learner uses the '
            'source\'s fresh-learner field or the experiment\'s learner named "fresh" (same seed).</p>']
    any_fresh = any_auc = any_diag = any_cap = False
    for e in r_exps(ctx.coll):
        parts = []
        if any(r.diag is not None for r in e.runs):
            any_diag = True
            parts.append(line_fig(ctx, cid("diag", e.slug), "diag_curves", "New-task learning over training time",
                                  "seed mean; long streams shown as bin means", e, "task (training order)",
                                  "score right after learning", exp=e.id))
        if ctx.val("fresh_ratio_dots", exp=e.id)["rows"]:
            any_fresh = True
            parts.append(dots_fig(ctx, cid("fresh", e.slug), "fresh_ratio_dots", "Adaptation relative to a fresh learner",
                                  f'late-task score ratio (last {ctx.const("20%")} of tasks); ratio one = as plastic as a fresh '
                                  f'learner', e, "ratio to fresh learner", exp=e.id))
        if any(r.curves for r in e.runs):
            any_auc = True
            parts.append(dots_fig(ctx, cid("auc", e.slug), "auc_dots", "Learning-curve area",
                                  "mean area under each task's within-task learning curve", e, "learning-curve area",
                                  exp=e.id))
        if any("diagnostics_end" in r.extras for r in e.runs):
            parts.append(dots_fig(ctx, cid("erank", e.slug), "diagnostic_dots", "Effective rank (end of stream)",
                                  "mean over hidden layers, source diagnostics", e, "effective rank", exp=e.id,
                                  key="eff_rank"))
            parts.append(dots_fig(ctx, cid("dormant", e.slug), "diagnostic_dots", "Dormant units (end of stream)",
                                  "fraction of ReDo-dormant units, mean over hidden layers", e, "dormant fraction",
                                  exp=e.id, key="dormant_frac"))
        if any("locked_frac_by_task" in r.extras for r in e.runs):
            any_cap = True
            parts.append(line_fig(ctx, cid("free", e.slug), "free_capacity", "Remaining free capacity",
                                  "fraction of slots not locked, after each task", e, "task", "free fraction",
                                  exp=e.id))
        if parts:
            body.append(f'<h2 id="{esc(e.slug)}">{etitle(ctx, e)}</h2>{exp_header(ctx, e)}<div class="grid2">'
                        + "".join(parts) + '</div>')
    if not any_fresh:
        body.append(ctx.nodata("Adaptation speed relative to a fresh learner", "EVAL-HARDEN metric D"))
    if not any_cap:
        body.append(ctx.nodata("Remaining free capacity", "PROTOCOL v1 diagnostics()"))
    return "".join(body)


# ------------------------------------------------------------------------------------------------------ cumulative
def cumulative(ctx):
    body = ['<p class="lead">Generalisation beyond the trained samples: out-of-distribution or held-out scores, novel '
            'configurations and zero-shot return on unseen objectives, as recorded by each source. These are '
            'single-team legacy measurements; several used privileged context codes (⚑ on the experiment page).</p>']
    labels = {"R_ood": ("Out-of-distribution transfer", "out-of-distribution score"),
              "R_unseen": ("Zero-shot planning return on unseen objectives", "normalised return"),
              "heldout_rows": ("Held-out transfer", "held-out score"),
              "heldout": ("Novel-configuration composition", "held-out novel-configuration accuracy")}
    seen = set()
    for e in r_exps(ctx.coll):
        k = ctx.val("transfer_curves", exp=e.id)["kind"]
        if not k:
            continue
        seen.add(k)
        t, y = labels[k]
        body.append(f'<h2 id="{esc(e.slug)}">{etitle(ctx, e)}</h2>{exp_header(ctx, e)}')
        body.append(line_fig(ctx, cid("transfer", e.slug), "transfer_curves", t, "seed mean with " + ctx.const("95%") + " band", e,
                             "tasks trained", y, exp=e.id))
    if "R_unseen" not in seen:
        body.append(ctx.nodata("Zero-shot planning return", "causal-world control experiments"))
    body.append(ctx.nodata("Learning efficiency on previously unseen mechanisms",
                           "BENCH unseen-mechanism benchmarks (E-B family) on the PROTOCOL v1 evaluator"))
    body.append(ctx.nodata("Performance with external retrieval disabled",
                           "CAM-REHAB Stage F ablations (retrieval disabled vs enabled)"))
    body.append(ctx.nodata("Difference from the initial model",
                           "PROTOCOL v1 frozen reference snapshots (EVAL-HARDEN) and CAM-REHAB frozen-CAM controls",
                           "Legacy baselines include a frozen random network; see the architecture comparison."))
    return "".join(body)


# ------------------------------------------------------------------------------------------------------ growth
def growth(ctx):
    body = [f'<p class="lead">Growth classification rule (declared): increments of the resource since the first '
            f'measurement are regressed on increments of experience in log-log space per seed (at least '
            f'{ctx.const("4")} later points, every seed fit R² ≥ {ctx.const("0.9")}); with at least '
            f'{ctx.const("2")} seeds the {ctx.const("95%")} interval of the exponent decides: inside '
            f'{ctx.const("[0.9, 1.1]")} linear, entirely below sublinear, entirely above superlinear; otherwise '
            f'inconclusive. Constant resources are reported as constant.</p>']
    for e in r_exps(ctx.coll):
        if not any(r.resources for r in e.runs):
            continue
        body.append(f'<h2 id="{esc(e.slug)}">{etitle(ctx, e)}</h2>{exp_header(ctx, e)}<div class="grid2">')
        for key, lab in (("n_params_total", "total parameters"), ("persistent_bytes", "persistent bytes"),
                         ("n_params_active", "active parameters"), ("stored_samples", "stored raw samples")):
            if not any(r.resources and isinstance(r.resources[0], dict) and key in r.resources[0] for r in e.runs):
                continue
            body.append(line_fig(ctx, cid("growth", e.slug, key), "growth_runs", lab.capitalize() + " vs experience",
                                 "seed mean after each evaluated row", e, "tasks trained", lab, ylog=True,
                                 exp=e.id, key=key))
        body.append('</div>')
        rows = []
        for l in e.learners():
            r = first_run(e, l)
            cells = []
            for key in ("n_params_total", "persistent_bytes"):
                cls = ctx.val("growth_class", exp=e.id, learner=l, key=key)
                if cls is None:
                    cells.append('<td class="unk">n/a</td>')
                    continue
                sl = ctx.val("growth_class", exp=e.id, learner=l, key=key, out="slope")
                extra = ""
                if sl is not None and cls not in ("constant",):
                    extra = f' · exponent {ctx.num("growth_class", exp=e.id, learner=l, key=key, out="slope")}'
                    if ctx.val("growth_class", exp=e.id, learner=l, key=key, out="lo") is not None:
                        extra += (f' [{ctx.num("growth_class", exp=e.id, learner=l, key=key, out="lo")}, '
                                  f'{ctx.num("growth_class", exp=e.id, learner=l, key=key, out="hi")}]')
                cells.append(f'<td>{esc(cls)}{extra}</td>')
            rows.append(f'<tr><td>{learner_cell(ctx, r)}</td>{"".join(cells)}</tr>')
        body.append('<div class="tablewrap"><table><thead><tr><th>learner</th><th>parameters growth</th>'
                    '<th>persistent-state growth</th></tr></thead><tbody>' + "".join(rows) + '</tbody></table></div>')
    # measured series
    for e in ctx.coll.experiments.values():
        kinds = sorted({s.kind for s in e.series if s.kind.startswith("growth.")})
        if not kinds:
            continue
        body.append(f'<h2 id="{esc(e.slug)}">{etitle(ctx, e)}</h2>{exp_header(ctx, e)}<div class="grid2">')
        for k in kinds:
            unit = next((s.meta.get("x_unit") for s in e.series if s.kind == k and s.meta.get("x_unit")), "x")
            body.append(line_fig(ctx, cid("series", e.slug, k), "series_lines", k.split(".", 1)[1].replace("_", " "),
                                 "seed mean per label", e, unit, k.split(".", 1)[1].replace("_", " "), ylog=True,
                                 exp=e.id, kind=k))
        body.append('</div>')
    body.append(_resource_breakdown(ctx))
    body.append(ctx.nodata("Persistent-state breakdown (raw archive, analytic statistics, optimizer, router, "
                           "historical versions) for a candidate", "PROTOCOL v1 resources.json written by the "
                           "evaluator", "Legacy runs report only the fields listed in the breakdown table above."))
    body.append(ctx.nodata("Parameters per independent discovered mechanism",
                           "mechanism-discovery benchmarks with learned (not oracle) mechanism identities"))
    return "".join(body)


def _resource_breakdown(ctx):
    rows = []
    for e in r_exps(ctx.coll):
        for l in _slots(e):
            r = first_run(e, l)
            rf = r.resources_final or {}
            keys = [k for k, v in rf.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if not keys:
                continue
            cells = " · ".join(f'{esc(k)} {ctx.num("run_res", fmt="bytes" if "bytes" in k else "auto", run=r.key, key=k)}'
                               for k in keys)
            rows.append(f'<tr><td>{exp_link(ctx, e)}</td><td>{learner_cell(ctx, r)}</td>'
                        f'<td>{ctx.lbl(r.seed, r.src.path)}</td><td>{cells}</td></tr>')
    if not rows:
        return ""
    return ('<h2>Final resource fields recorded by each source (highlighted learners, first seed)</h2>'
            '<div class="tablewrap"><table><thead><tr><th>experiment</th><th>learner</th><th>seed</th>'
            '<th>fields as recorded</th></tr></thead><tbody>' + "".join(rows) + '</tbody></table></div>')


# ------------------------------------------------------------------------------------------------------ mechanisms
def mechanisms(ctx):
    body = ['<p class="lead">Mechanism discovery as recorded by the mechanism-library prototypes. Caveat from the '
            'teams\' own reports: several runs route with oracle mechanism identities or context codes.</p>']
    c = ctx.coll
    any_ = False
    for e in c.experiments.values():
        kinds = sorted({s.kind for s in e.series if s.kind.startswith("mech.")})
        if not kinds:
            continue
        any_ = True
        body.append(f'<h2 id="{esc(e.slug)}">{etitle(ctx, e)}</h2>{exp_header(ctx, e)}')
        for n in e.notes[1:]:
            body.append(f'<p class="lead">{esc(n)}</p>')
        if "mech.modules" in kinds:
            body.append(line_fig(ctx, cid("mech", e.slug, "modules"), "series_lines", "Learned modules over the stream",
                                 "seed mean; dashed line = true number of mechanism versions in the generator", e,
                                 "segment", "modules", exp=e.id, kind="mech.modules"))
        if "mech.learned_vs_true" in kinds:
            body.append(ctx.chart(cid("mech", e.slug, "lvt"), "xy_series",
                                  lambda d: svg.groups_scatter(d["groups"], "true (variant, mechanism) pairs",
                                                               "learned modules", identity=True),
                                  title="Learned versus oracle mechanism counts", desc="all seeds; y = x reference",
                                  ex=e, exp=e.id, kind="mech.learned_vs_true"))
        spawn = [k for k in kinds if k in ("mech.false_spawns", "mech.true_spawns")]
        if spawn:
            groups = []
            for k in spawn:
                groups.append(k)
            body.append(ctx.chart(cid("mech", e.slug, "spawns"), "xy_series_multi",
                                  lambda d: svg.groups_scatter(d["groups"], "change-detection threshold tau",
                                                               "spawn count"),
                                  title="True and false module spawns", desc="per seed and threshold", ex=e,
                                  exp=e.id, kinds=spawn))
    if not any_:
        body.append(ctx.nodata("Mechanism discovery", "mechanism-library experiments"))
    for t in ("Reused versus revised mechanisms", "Recurring regime recovery", "Mechanism dependency graph",
              "Compositional reuse", "Time until discovery"):
        body.append(ctx.nodata(t, "PROTOCOL v1 mechanism benchmarks (BENCH) with learner diagnostics() exposing "
                                  "module events; X3's event log could support some of these but is not yet adapted"))
    return "".join(body)


# ------------------------------------------------------------------------------------------------------ integrity
CATS = ["bitwise", "fresh-process", "drift", "residual", "orthogonality", "condition", "symmetry", "state"]


def integrity(ctx):
    c = ctx.coll
    body = ['<p class="lead">Numerical-integrity measurements read from the sources. A check passes or fails only '
            'when the source declares a flag or a pre-registered criterion, or when the observatory rule is an '
            'identity between two fields of the same record (stated per check); otherwise the value is shown '
            'without a verdict. Bitwise identity and tolerance equality are reported separately.</p>']
    rows = []
    for e in c.experiments.values():
        for cat in CATS:
            if not any(ch.category == cat for ch in e.checks):
                continue
            a = dict(exp=e.id, category=cat)
            rows.append(f'<tr><td>{exp_link(ctx, e)}</td><td>{esc(cat)}</td>'
                        f'<td class="r">{ctx.num("n_checks", **a)}</td>'
                        f'<td class="r ok">{ctx.num("n_checks", passed="true", claimed=True, **a)}</td>'
                        f'<td class="r bad">{ctx.num("n_checks", passed="false", claimed=True, **a)}</td>'
                        f'<td class="r">{ctx.num("n_checks", passed="true", claimed=False, **a)} / '
                        f'{ctx.num("n_checks", passed="false", claimed=False, **a)}</td>'
                        f'<td class="r unk">{ctx.num("n_checks", passed="none", **a)}</td>'
                        f'<td class="r">{ctx.num("check_max", **a)}</td></tr>')
    body.append('<div class="tablewrap"><table><thead><tr><th>artefact group</th><th>category</th><th class="r">checks</th>'
                '<th class="r">claimed: pass</th><th class="r">claimed: FAIL</th>'
                '<th class="r">measured property / ablation: holds / does not hold</th><th class="r">no criterion</th>'
                '<th class="r">max |value|</th></tr></thead><tbody>' + "".join(rows) + '</tbody></table></div>'
                '<p class="lead">"Claimed" = a guarantee the team claims or pre-registered (e.g. bit-exact probes of '
                'bitwise-protected slot memory, reload identity, the E-A1 tolerance). Measured properties (thread-count '
                'determinism, batch-composition identity) and unprotected ablations (PSM without protection, MLP, '
                'analytic baselines on the same probes) are shown with their outcome but are not failures.</p>')
    if "R1-E-A1" in c.experiments:
        e = c.experiments["R1-E-A1"]
        body.append(f'<h2>{etitle(ctx, e)}</h2>{exp_header(ctx, e)}')
        body.append(ctx.chart("ea1-scatter", "ea1_scatter",
                              lambda d: svg.groups_scatter(d["groups"], "condition number of A", "relative weight error",
                                                           xlog=True, ylog=True),
                              title="Solver error versus conditioning",
                              desc="float64 ridge (pre-registered) and the two float32 solvers; every row and seed",
                              ex=e, exp=e.id, solvers=["ridge_f64", "ridge_f32", "rlsinv_f32"]))
    body.append('<h2>Distribution of check values by category</h2><div class="grid2">')
    for cat in CATS:
        exps = [e for e in c.experiments.values() if any(ch.category == cat for ch in e.checks)]
        if not exps:
            body.append(ctx.nodata(f"{cat} checks", "PROTOCOL v1 metric A/B integrity manifests"))
            continue
        body.append(ctx.chart(cid("strip", cat), "check_strip",
                              lambda d: svg.dot_ci_chart(d["rows"], "|value| (log scale; zero values not drawn)",
                                                         xlog=True),
                              title=f"{cat} checks", desc="one dot per check; row = artefact group", ex=None,
                              exps=[e.id for e in exps], category=cat))
    body.append('</div>')
    body.append(ctx.nodata("Condition numbers, symmetry errors of stored statistics",
                           "PROTOCOL v1 metric B (EVAL-HARDEN) — legacy condition numbers appear only in E-A1"))
    return "".join(body)


# ------------------------------------------------------------------------------------------------------ comparison
def comparison(ctx):
    c = ctx.coll
    body = ['<p class="lead">Side-by-side comparison within each experiment (never across benchmarks: scores have '
            'different scales). Dots = seeds, tick = mean, bar = ' + ctx.const("95%") + ' t-interval. Resource values are each source\'s '
            'own accounting. Categories are an observatory display label, listed below.</p>']
    present = {r.family for r in c.all_runs()}
    body.append('<div class="tablewrap"><table><thead><tr><th>category (operator directive, observatory section)</th><th>learners</th>'
                '</tr></thead><tbody>')
    for cat in CATEGORIES:
        names = sorted({(r.learner, r.src.path) for r in c.all_runs() if r.family == cat})
        if not names:
            continue
        shown = ", ".join(ctx.lbl(n, p) for n, p in names[:12]) + (" …" if len(names) > 12 else "")
        body.append(f'<tr><td>{esc(cat)}</td><td>{shown}</td></tr>')
    body.append('</tbody></table></div>')
    if "existing CAM" not in present:
        body.append(ctx.nodata("Existing CAM", "CAM-REHAB-A faithful CAM research baseline on controlled tasks"))
    if "proposed hybrid variant" not in present:
        body.append(ctx.nodata("Proposed hybrid variants", "wave-2 V0–V3 prototypes on the PROTOCOL v1 evaluator"))
    for e in r_exps(c):
        body.append(f'<h2 id="{esc(e.slug)}">{etitle(ctx, e)}</h2>{exp_header(ctx, e)}<div class="grid2">')
        for field, xlog in (("acc_final", False), ("F_max_final", False), ("learning_acc", False),
                            ("persistent_bytes", True), ("train_flops", True)):
            if not has_field(ctx, e, field):
                continue
            body.append(dots_fig(ctx, cid("cmp", e.slug, field), "learner_dots", FIELDS[field][0], "", e,
                                 FIELDS[field][0], xlog=xlog, exp=e.id, field=field))
        body.append('</div>')
    return "".join(body)


# ------------------------------------------------------------------------------------------------------ pareto
PAIRS = [("learning_acc", "F_mean_final", "Retention versus new-task learning", "low"),
         ("persistent_bytes", "F_mean_final", "Retention versus memory", "low"),
         ("persistent_bytes", "transfer_final", "Transfer versus memory", "high"),
         ("late_learning_acc", "F_max_final", "Plasticity versus protection", "low"),
         ("train_flops", "acc_final", "Final performance versus compute", "high")]


def pareto(ctx):
    c = ctx.coll
    body = ['<p class="lead">Trade-offs, not a single score. Each point is one learner (seed mean); highlighted and '
            'labelled points are non-dominated (Pareto-optimal) within the experiment under the stated directions. '
            'Memory and compute axes are logarithmic.</p>']
    for e in r_exps(c):
        figs = []
        for xf, yf, title, yb in PAIRS:
            if not (has_field(ctx, e, xf) and has_field(ctx, e, yf)):
                continue
            xb = FIELDS[xf][2]
            d = ctx.val("pareto", exp=e.id, xf=xf, yf=yf, xb=xb, yb=yb)
            if len(d["points"]) < 2:
                continue
            xlog = xf in ("persistent_bytes", "train_flops")
            figs.append(ctx.chart(cid("pareto", e.slug, xf, yf), "pareto",
                                  lambda d, xf=xf, yf=yf, xlog=xlog: svg.scatter_chart(
                                      d["points"], FIELDS[xf][0], FIELDS[yf][0], d["front"], xlog=xlog,
                                      x_better=d["x_better"], y_better=d["y_better"]),
                                  title=title, desc=("better: " + ("higher" if xb == "high" else "lower") + " "
                                                     + FIELDS[xf][0] + ", " + ("higher" if yb == "high" else "lower")
                                                     + " " + FIELDS[yf][0]),
                                  ex=e, exp=e.id, xf=xf, yf=yf, xb=xb, yb=yb))
        if figs:
            body.append(f'<h2 id="{esc(e.slug)}">{etitle(ctx, e)}</h2>{exp_header(ctx, e)}<div class="grid2">'
                        + "".join(figs) + '</div>')
    body.append(ctx.nodata("Parameter growth versus mechanism discovery",
                           "mechanism benchmarks reporting both learned-mechanism counts and persistent state per "
                           "learner (the mechanism-library series on the growth and mechanisms pages are oracle-routed)"))
    return "".join(body)


# ------------------------------------------------------------------------------------------------------ experiments
def experiments_index(ctx):
    c = ctx.coll
    rows = []
    for e in c.experiments.values():
        man = ctx.src_link(e.manifest) if e.manifest else "none registered"
        rep = ctx.src_link(e.report) if e.report else ""
        rows.append(f'<tr><td>{exp_link(ctx, e)}</td><td>{esc(e.kind)}</td><td>{esc(e.team)}</td><td>{etitle(ctx, e)}</td>'
                    f'<td>{man}</td><td>{rep}</td><td class="r">{ctx.num("n_sources_exp", exp=e.id)}</td></tr>')
    inv = []
    for pat, n, adapted, note in c.inventory:
        inv.append(f'<tr><td><code class="src">{esc(pat)}</code></td><td>{esc(adapted)}</td><td>{esc(note)}</td></tr>')
    return ('<p class="lead">Every ingested experiment or artefact group. Manifests exist only for PROTOCOL v1 '
            'experiments and for E-A1 / ICL; other Round-1 work links the team report. The full inventory of legacy '
            'files, including files not yet adapted, is in <a class="src" href="' + ctx.rel_root() +
            '/observatory/SOURCES.md">observatory/SOURCES.md</a>.</p>'
            '<div class="tablewrap"><table><thead><tr><th>id</th><th>kind</th><th>team</th><th>title</th>'
            '<th>manifest</th><th>report</th><th class="r">source files</th></tr></thead><tbody>'
            + "".join(rows) + '</tbody></table></div>')


def experiment_page(ctx, e):
    body = [exp_header(ctx, e)]
    if e.question:
        body.append(f'<p class="lead">Question: {equestion(ctx, e)}</p>')
    if e.kind == "protocol-v1" and e.notes:
        body.append('<pre class="src">' + esc("\n".join(e.notes)) + '</pre>')
    else:
        for n in e.notes:
            body.append(f'<p class="lead">{esc(n)}</p>')
    body.append(f'<p>manifest: {ctx.src_link(e.manifest) if e.manifest else "none registered"}'
                f'{" · team report: " + ctx.src_link(e.report) if e.report else ""}'
                f'{(" · recorded code revision: <span class=commit>" + esc(e.code_rev) + "</span>") if e.code_rev else ""}'
                f'</p>')
    priv = sorted({r.privileged for r in e.runs if r.privileged})
    if priv:
        body.append('<p class="lead"><span class="priv">⚑</span> privileged information used by some runs: '
                    + esc("; ".join(priv)) + '</p>')
    if e.kind == "protocol-v1" and e.runs:
        body.append(_evaluator_metrics(ctx, e))
    if e.runs:
        body.append('<h2>Final results per learner</h2>' + final_table(ctx, e))
        body.append('<h2>Forgetting over time</h2><div class="grid2">')
        for stat in ("F_mean", "F_max"):
            body.append(line_fig(ctx, cid("forg", e.slug, stat), "forgetting_curves", STAT_LABEL[stat], "", e,
                                 "tasks trained", STAT_LABEL[stat], exp=e.id, stat=stat))
        body.append('</div><h2>Retention matrices, every run</h2>' + legend(ctx, e))
        body.append('<div class="grid3">' + "".join(f'<div class="heatcell">{heat_fig(ctx, r, tips=(r is first_run(e, r.learner)))}</div>'
                                          for r in e.runs)
                    + '</div>')
    if e.checks:
        rows = []
        for i, ch in enumerate(e.checks):
            if ch.passed is None:
                verdict = '<span class="unk">no criterion</span>'
            elif ch.claimed:
                verdict = '<span class="ok">pass</span>' if ch.passed else '<span class="bad">FAIL</span>'
            else:
                verdict = ('<span class="unk">holds (measured property / ablation)</span>' if ch.passed else
                           '<span class="unk">does not hold (measured property / ablation; not a failure)</span>')
            rows.append(f'<tr><td>{esc(ch.category)}</td><td>{esc(ch.name)}</td><td>{ctx.lbl(ch.scope, ch.src.path) if _in_src(ctx, ch) else _scope(ctx, ch)}</td>'
                        f'<td class="r">{ctx.num("check_value", exp=e.id, idx=i)}</td><td>{verdict}</td>'
                        f'<td>{esc(ch.criterion)}</td><td>{ctx.src_link(ch.src.path, "source")} '
                        f'<code class="src">{esc(ch.ptr)}</code></td></tr>')
        body.append('<h2>Integrity checks</h2><div class="tablewrap"><table><thead><tr><th>category</th><th>check</th>'
                    '<th>scope</th><th class="r">value</th><th>verdict</th><th>criterion</th><th>where</th></tr>'
                    '</thead><tbody>' + "".join(rows) + '</tbody></table></div>')
    if e.series:
        body.append('<h2>Measured series</h2><div class="grid2">')
        for k in sorted({s.kind for s in e.series}):
            if k in ("mech.false_spawns", "mech.true_spawns", "mech.learned_vs_true"):
                continue
            body.append(line_fig(ctx, cid("series", e.slug, k), "series_lines", k, "seed mean per label", e,
                                 next((s.meta.get("x_unit") for s in e.series if s.kind == k and s.meta.get("x_unit")),
                                      "x"), k, exp=e.id, kind=k))
        body.append('</div>')
    srows = "".join(f'<tr><td>{ctx.src_link(s.path)}</td><td><code class="src">{esc(s.sha256[:16])}</code></td>'
                    f'<td>{ctx.commit_link(s)}</td></tr>' for s in e.sources())
    body.append(f'<h2 id="sources">Source files</h2><div class="tablewrap"><table><thead><tr><th>file</th>'
                f'<th>sha256 (prefix)</th><th>last commit</th></tr></thead><tbody>{srows}</tbody></table></div>')
    return "".join(body)


def _in_src(ctx, ch):
    return False


def _scope(ctx, ch):
    """Scopes are assembled by adapters from source fields; shown as source-derived text (class lbl-multi)."""
    return f'<span class="scope" data-src="{esc(ch.src.path)}">{esc(ch.scope)}</span>'


EVAL_METRICS = [("C", "final_mean", "final mean score"), ("C", "forgetting_mean", "mean forgetting"),
                ("C", "forgetting_worst", "worst forgetting"), ("C", "forgetting_worst_transient", "worst transient"),
                ("D", "acquisition_mean", "acquisition"), ("D", "late_ratio_to_fresh", "late plasticity vs fresh"),
                ("E", "n_lost_under_budget", "lost (not recoverable in budget)"),
                ("G", "forward_transfer_vs_fresh", "forward transfer vs fresh")]


def _evaluator_metrics(ctx, e):
    """PROTOCOL v1 metrics exactly as computed by the independent evaluator (metrics.json), per cell."""
    import json as _json
    head = "".join(f'<th class="r">{esc(lab)}</th>' for _, _, lab in EVAL_METRICS)
    rows = []
    for r in e.runs:
        mp = r.extras.get("file:metrics.json")
        if not mp:
            continue
        m = ctx.coll.reg.json(mp)
        cells = []
        for sec, key, _ in EVAL_METRICS:
            v = (m.get(sec) or {}).get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                cells.append(f'<td class="r">{ctx.num("json", path=mp, pointer="/" + sec + "/" + key)}</td>')
            else:
                cells.append('<td class="r unk">n/a</td>')
        flags = [k for k, v in (m.get("flags") or {}).items() if v is True]
        rows.append(f'<tr><td>{learner_cell(ctx, r)}</td><td>{ctx.lbl(r.seed, r.extras.get("file:cell.json", mp))}</td>'
                    f'{"".join(cells)}<td>{", ".join(ctx.lbl(x, mp) for x in flags) if flags else "none"}</td>'
                    f'<td>{ctx.src_link(mp, "metrics.json")}</td></tr>')
    if not rows:
        return ""
    return ('<h2>Evaluator metrics (PROTOCOL v1, computed by the independent evaluator)</h2>'
            '<div class="tablewrap"><table><thead><tr><th>learner</th><th>seed</th>' + head +
            '<th>flags raised</th><th>file</th></tr></thead><tbody>' + "".join(rows) + '</tbody></table></div>')
