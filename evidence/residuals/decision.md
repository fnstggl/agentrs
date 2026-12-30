# A generated memory update can be tested. A simple script is equally effective here.

[Freeze](https://github.com/fnstggl/agentrs/commit/5780fc19c02742c9e6a78453bd0ccac6a1b28d61) · [Results](report.json) · [Raw transactions](main.jsonl) · [Mechanism](../lab/delayed_residual.py) · [Test constructor](../lab/delayed_challenge.py)

## Why the original fit was wrong

In the development example with coefficients 1,2,1 the 16 reset words never revealed one reachable transition of the second memory bit. The predicted stream fit every training bit but matched only 19/64 longer words in full. An audit found a shortest failing sequence. Separately, the challenger received only the inferred graph and training records. It traversed reachable states, changed terminal cell 26, checked both programs on the training set and generated [7,7,2,0,0]. Their predictions were [0,0,1,0,0] and [0,0,1,0,1]. The actual reply selected the latter. Product search then certified all finite input sequences. That extra question is post-hoc. At the same 16-word cap in smoke.log, reserving the final four words ahead of time also repaired it. Both the pilot and its failures stay.

## Within 16 trajectories

The learner treats the instantaneous prediction error as a possible hidden state and then tries to predict that error one tick ahead. Another contradiction lets it posit another delayed register. The resulting executable updates are inferred from input and output streams. The learner gets an alphabet and reset, a commitment to a triangular update order and a special assumption that a hidden bit reversibly modifies a base answer with zero acting as identity. For binary observations this condition uniquely specifies XOR. An implementation with that operation supplied directly recovered the same pooled graphs. Obtaining the operator from a previous task was unnecessary. This is a precise limit on the transfer claim.

16 paired input draws per formula. One word contains 24 input symbols and 24 output bits. A fit at 16 used 384 output bits. The graph was frozen and refitted in separate processes at 16 and 32. The score requires every finite word to agree. The judge explores the finite product of generated states and signed carry states and records a shortest counterexample on failure. The readout audit independently evaluates transitions from the tables. This is an internal reproduction with known target kinds, not independent external validation.

| Method | Exact on the 64 nontrivial cases |
| --- | ---: |
| Passive data, pooled fit at 16 | 56 |
| Active, 12 common plus 4 reserved, refit at 16 or 32 | 64 |
| Same-data restart at 16 | 64 |
| Same-data restart at 32 | 64 |
| Fixed arithmetic family given, all coefficients searched | 64 |
| Post-hoc blind coverage schedule, pooled fit at 16 | 64 |

All 16 unchanged cases passed. All 128 register cuts across nontrivial tasks disrupted exactness before refit. This does not establish destruction of an advantage over restart. There was no such advantage. All fitted heads were identity. 62/64 cold graphs at 16 were byte-identical, the other two behaviorally equivalent. The active solution took 2.503 process CPU seconds versus 1.827 in pooled reconstruction on the nontrivial cases. These are partial measurements on one machine, including buying only for live. No all-in claim.

The paired improvement in exactness against passive was 12.50 points [4.69,21.88], conditional on these four formulas. Six of the eight recovered failures came from one formula. The active method generated 22 probes in 14 recipients. Against restart the difference and interval were zero. The simplest competing explanation survives. After inspecting the probes I tried four fixed words covering every symbol after two maximum or minimum symbols and allowing time for a delayed response. The script never reads a reply to choose an action. It also solved every case. Its success is a post-hoc challenge only. Keep this control. No G2 pass, no further scalar-adder trials and no later stage changes.

From evidence run python -m residuals.audit and python -m residuals.script. In script.jsonl a null witness indicates exactness. See plan.md for the original commands and preserve all pilot logs. The selected regression command is in regression.txt.
