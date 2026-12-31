# Repeated decisions with the same bound table

A separate operational test on the Pulse tapes, conditional on
the 16-order medoid table. Is retaining the learned two-contact
choice worth at least a 20% cumulative CPU reduction while
losing less than .02 quality per class and deadline? Use the
original two-contact procedure and its 10,000-example state.
No further changes to learning or sensing. Request decisions
at 16, 20, 24 and 32. A separate structural comparison already
permits new motion inference on all 32 orders.

Charge each service the original binding, loading the same
prior once, all updates and decisions, state serialization,
compilation and fresh calibration. Account for paired buyer
and judge costs separately. Keep five CPU seconds per fit
with the startup charge at the first call, twenty cumulatively,
512 MiB, one thread. A missed or late release scores zero.
Keep an unaltered known control when compatible. The same
public menu and binding may be used throughout.

* Fresh recomputes all 451 predictions and scores per call.
* Cache stores the previous simulated observations, appending
  only newly arrived columns. Recompute scores and calibration.
* Increment also updates the seven counts used to choose each
  offset. These three alternatives must emit identical graphs.
* Warm uses the same incremental data. Keep the previous
  installed graph if it predicted every newly arrived reply
  with its previous head. Otherwise search again. Every
  released graph gets a new calibration.
* Erase uses the identical shortcut with the previous chosen
  edges removed. Retain the ordinary raw and calibration data
  and recompute the previous head for this empty graph.
* Frozen is a generic cache of the graph from the first call,
  with a fresh head at every request.

Also charge a single decision at 32 including prior and
binding. No method may use an unseen order to decide whether
to skip work. Report quality, costs, disagreements and skipped
work separately. Efficiency requires supported savings over
the best matched alternative, including ordinary caches and
the erased variant, with simultaneous quality protection.
