# What can the learner actually find out?

Development evidence for [A01–B10](TICKETS.md). This is an identification and implementation result. No human, generalization or invention score is claimed here.

## Reproduction and access

On Python 3.12.16 and NumPy 2.3.5 with one BLAS thread the [original instructions](INVENTION.md) reproduced the sign replay, all four raw seed files and the aggregate *byte for byte*. Counting the old fixture again gives six of eight one-sided selectors and 0.952393 versus 0.394897 on both goals. Repeating the sign runs and 16 paired training seeds took 41.94 s elapsed locally. These are the same cases. No new independent sample is implied.

Run from evidence with one BLAS thread.

```sh
python roadmap.py check
python -m unittest test_schema test_port test_boundary test_run test_console test_oracle test_challenge test_scan
python -m lab.run lab_fixture.json
python -m lab.run > /tmp/agentrs_fixture.json
python -m lab.bounds
```

[Saved public episode and weights](lab_fixture.json) · [Caller](lab/run.py) · [Wire format](lab/schema.py) · [Source split](lab/split.py)

The old selector's final weights come from the original training function. The isolated actor adapter uses the same forward arithmetic. A supplied signed-projection reader predicts both alternatives and emits 64 binary actions. An independent Python process reads these actions and fresh grading cases only. The single example solved 32/32 disagreement cases after one intervention costing .03. Offline replay recomputes the decisions, pre-reply predictions, artifact, grade and deterministic episode bill. It does not match wall time or memory. The run record separates verification work, including the second fit, from deployment.

A first audit found that replay checked only transition fees and compared normalized policy outputs. The corrected tests include a deliberately altered transport bill, a corrupted export, raw logits, ordered public records, host metadata changes and a deliberate truth leak. Process separation removes the grader and host from the normal policy import path. This protects against accidental mixing in audited code. It provides no security guarantee for hostile Python code. The source manifest can detect renamed generators and matching canonical truth tables only if supplied the relevant source and canonical bytes. All control and console variants are development material. No independent source has been allocated to confirmation.

## The value of one more action

[Exact calculations](console_bounds.json) · [Independent exhaustive check](lab/oracle.py) · [World constructors](lab/worlds) · [Deployment](lab/deploy.py)

In one toy circuit there are three active buttons and six equally likely ways to wire them. Two settings have to change together before the hidden alternatives disagree. Presses show the changed settings. Only a paid measurement reveals the lamps. Solve a new configuration by deciding whether to toggle a lamp to reach the requested state. Success is worth one, a press costs .005 and a sample .03. A fresh instance of this comparison has two equiprobable laws. The evaluator knows the candidate distribution. The acting learner receives neither this distribution nor a diagnostic label.

| Moves available | Optimal expected net return, hidden bindings | Given the wiring, law still hidden |
|---|---:|---:|
| 2 | .5000 | .5000 |
| 3 | .6483 | .9600 |
| 4 | .9567 | .9600 |

At three moves a guess after a failed attempt gives 50% expected accuracy. The probability of pressing both useful buttons is one third. The raw ceiling is 2/3. The first calculation subtracted the entire .04 cost on every branch. The exhaustive tree exposed the mistake. A rational policy stops after one irrelevant press, after two presses if the second is irrelevant, and pays for a reading only if both were useful. The correct net mean is (.495 + .490 + .960)/3. With four moves the policy can always recover. With a .480 sample price and only three moves the best choice is to stop under hidden bindings and to investigate if given the wiring. This prior is an explicit small diagnostic. It does not describe every board.

A separate audit found an optimistic shortcut in the first conditional bounds. Both laws in a twin shared one actual mapping, implicitly giving the planner the wiring. In the ordinary two-move twin task, conditioning on that wiring gives .965. Averaging over all 720 possible permutations and both drivers *before choosing* gives only .651667. Each of the six presses is equally good. The chance of a useful press is 2/6 and the agent can see whether it succeeded before purchasing a reading. An agent cannot reach 80% raw accuracy on this cell under that budget.

Direct, joint and drift twins can also share exactly the same start. Separate best actions for them assume a privileged class. A second public calculation mixes equally frequent regimes and both possible drivers of the requested lamp. In the joint and drift regimes the change is active half the time. At 0, 1, 2 and 3 moves, optimal expected net returns on the common non-commissioned domain are .61905, .66048, .84379 and .88652. At one move read immediately, at two moves press then read, and at three moves start with a reading. The mixed and single-regime scores have different denominators. Never average those scores or demand incompatible choices from the same visible prefix.

The dynamic program and a separate exhaustive traversal of real console transitions agree at short horizons. Across 32 generated seeds, direct, two-latch and three-latch twins take 2, 3 and 4 moves including measurement. The locked pair has no separator. Changing the goal on the direct stratum requires switching between disjoint sets of best first presses. Inverting the desired target preserves the sets. These are distribution-conditional bounds. If a binding is shuffled invisibly, never score a first action as if the learner could already see it.

## Scope of the checks

An ordinary reset restores settings without issuing a free reading. New readings cost one sample. Compensation, joint dependence, a changed mechanism and sufficient prior evidence are separate controls. Fixed XOR-only button effects cannot force a separating sequence if every single press preserves equality. The coupled fixture deliberately uses nonlinear latches. The label from [detect](lab/probes.py) is descriptive only. A deletion test rejects a redundant pair of canceling presses by checking shorter subsequences. It remains necessary to selectively interrupt and restore the comparison.

Freeze all 64 actions before grading. Exclude the eight initial configurations and any paid readings. For different trajectories score the common remaining configurations and report their count. Disagreement-only scoring isolates hidden-bit identification. It must be identified separately from accuracy over all configurations. A separate two-target test freezes both output actions after a fixed twelve-command investigation by a public signed-projection reader. The grader then switches the target. On each twin the new action achieves 100% and keeping the old action achieves zero. This is an engineered control. Invalid artifacts raise errors at the boundary. Evaluation must retain those errors as failures. The [local human interface](lab/human_port.py) was checked with a script through the same observations, prices, commands and scoring. It uses no deadline and requires a complete output table. No person was recruited or evaluated. The interface needs a matched study and appropriate authorization before any human claim.

Next decision is whether training on terminal consequences teaches useful multi-step action choices under the same cap. A supplied reader remains a control. A lower acquisition cost must survive comparison against a trained, observation-blind buyer with the same reader and a conventional planner.
