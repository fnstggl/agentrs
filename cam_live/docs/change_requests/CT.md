# Change requests of CT (history-dependent self-supervised target, PS-3; operator redirection 2026-11-28b §1)

## CT-1 — agent.py: record the learned novelty of every candidate at decision time (for CB, the agent.py owner)

**Status: proposed** (tested on a patched copy of the tree: `tests/predict/test_ct_history_cpc.py::
test_hook_records_the_learned_novelty_of_every_candidate_at_decision_time` passes with PYTHONPATH on the copy and is
skipped with this reason on the unpatched tree; the full-size staging run of docs/CT.md §4.2 ran on that copy —
`runs/cam_live/ct/code_94a4493_ct1`, 20 of 20 decisions with a recorded learned novelty for every candidate, no
`hcpc_error`).

**What.** In `CamLiveAgent.evaluate`, after `predictor.evaluate_candidates`, ask `predict.cpc.candidate_novelty_for`
for the history-CPC head's predicted share of new content in each candidate's result (read from the current window,
inside `_live()` like every other decision-time core call) and record it as `ev.extras["hcpc_novelty"]` /
`["hcpc_novelty_sd"]`. Without the head (section `history_cpc` off, the default) nothing is computed or recorded.
**No selection rule reads it** — recording only, so the decision is unchanged.

**Why.** The learned novelty is the neural, history-reading counterpart of CB's count-based outcome-novelty factor
(`_novelty_logp`): it generalises over actions by content and is learned by the continual learner from the agent's
own experience. Its decision-time values are needed to judge whether it is sound enough to enter selection / VOI
(docs/CT.md §4.4) — that judgement has to be made on what the runtime computed, not on a replay.

**Cost.** One extra core forward over the window per decision (the item embeddings are cached; the 50m core on the GPU).

**Exact diff** (against `agent.py` at `bd26a0e`; agent.py is unchanged up to `d1926c4`, where `patch -p1 --dry-run`
from the worktree root applies it cleanly):

```diff
--- a/cam_live/src/cam_live/agent.py
+++ b/cam_live/src/cam_live/agent.py
@@ -1992,6 +1992,19 @@
         if len(self.novelty_hist) > 4096:
             self.novelty_hist.pop(next(iter(self.novelty_hist)))
 
+    def _hcpc_novelty(self, items: Sequence[ExperienceItem], actions: Sequence[ActionSpec]
+                      ) -> Tuple[List[float], List[float]]:
+        """CT (``predict.cpc``): the history-CPC head's predicted share of new content in each candidate's result,
+        read from the current window (mean, sd); ([], []) when section ``history_cpc`` is off. Recorded only: no
+        selection rule reads it."""
+        try:
+            from .predict.cpc import candidate_novelty_for
+            with self._live():
+                return candidate_novelty_for(self.model, items, self._goal_text(), actions)
+        except Exception as e:  # noqa: BLE001 - a measurement; the decision goes on without it
+            self.last["hcpc_error"] = f"{type(e).__name__}: {e}"
+            return [], []
+
     def _report_limitation(self, decision: Decision, result: ActionResult) -> None:
         """CB (redirection section 3): a refusal or a resource limit is recorded once in the passive operator
         report; the agent does not wait for anything and the entry is never progress."""
@@ -2130,6 +2143,9 @@
             evals = self.predictor.evaluate_candidates(
                 items, self._goal_text(), cands, queries=self._queries_for, decision_id=did, objective_id=objective,
                 deadline=self._deadline(), objective_scale=self._scale(), compute_voi=True, generator=self.gen)
+        hc_mu, hc_sd = self._hcpc_novelty(items, [ev.action for ev in evals])
+        for ev, mu_, sd_ in zip(evals, hc_mu, hc_sd):    # CT: learned share of new content in the result (recorded)
+            ev.extras["hcpc_novelty"], ev.extras["hcpc_novelty_sd"] = mu_, sd_
         prior = self.last.get("prior") or {}
         for ev in evals:                                   # CB: inputs of rule backbone_prior (recorded always)
             nov = self._novelty_logp(ev.action)
```

## CT-2 — configuration: enable `history_cpc` (for the master; not proposed yet)

`history_cpc.enabled` is false by default. The evidence for and against turning it on is docs/CT.md §4 / §5; the
master decides. Enabling it changes nothing else (the head is created with the other heads; a checkpoint written
before CT restores with the head reported missing and freshly initialised, tested).
