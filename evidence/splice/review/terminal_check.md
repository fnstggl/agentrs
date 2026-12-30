# Independent terminal-bit review

From the evidence directory, run the reader with Python and a C++17 compiler. It builds the small aggregate counter in temporary storage.

```sh
python -B splice/review/test_terminal_check.py
python -B splice/review/terminal_check.py | cmp - splice/review/terminal_check.json
```

## Findings

The reader regenerated all 36 devices, paid sequences, disjoint evaluation words and replies from the stated streams. It checked reset relabeling, the constant, last-event and last-two-event controls, the true-transition refit, and exact readout error floors. A singleton under the last-two control has zero as its left event. Given a state partition, each state incurs at least the smaller of its two label counts, and a per-state majority attains this floor. Deployment fits the majority only on paid words, using the global majority when a state is uncovered and zero on ties.

The shortest continuation check enumerates every ordered pair of paid histories with the same current bit and a measured common extension giving different bits. It minimizes continuation length, then combined history length, then lexicographic order. The original archive contains 12 unnecessarily long pairs and one lexicographic discrepancy. Every original witness is valid. All 72 corrected prefixes match and all other fields agree. For example, iid4 case 9 at both caps can use histories (1) and (0) followed by (0). The original used (2,1) for the first history. Six of 36 cases had this type of conflict at 16 and 18 at 32. Failure to find such a pair does not certify a sufficient representation.

All 144 conventional support counts matched, including eight empty three-state fits. For all 136 nonempty supports, the predicted-bin digest, best expected total, minority total and realized vote score agreed. The reader also checked the table byte digest and direct majority score or missing status on all 432 archived fresh and frozen records. It accepts the archived merge and witness choices. It does not replay optimizer internals or timing. The paired-bit control contains a simple XOR relation. Each of the first two replies on its own leaves a fair target. Together the two determine it completely.

## What sixteen bits can identify

Fix event 0 as a cycle on four states in order from reset. Use any binary decoder with four distinct cyclic rotations. Twelve decoders qualify. Events 1 and 2 have eight unrestricted table entries, giving 12 × 4⁸ = 786,432 distinct behaviors even on nonempty words of length at most seven. Repeated 0 recovers the decoder in cycle order. After reaching any row with zero to three copies of 0, append the event of interest and then zero to three more copies of 0. The four replies identify the successor by its rotation.

An adaptive method with sixteen binary answers has at most 65,536 leaves for any fixed random seed. Certain identification on this subclass needs at least twenty answers. This is a worst-case full-behavior obstruction. It does not imply a specific error rate on a random finite test.

## Forecast ceiling

For s equal to three or four the counter loops over transition digits on r reachable states, 1 ≤ r ≤ s, using consecutive first-discovery names from reset. A canonical table represents (s−1)!/(s−r)! ways to name the other reachable states and s raised to 3(s−r) ways to fill unreachable entries. The counter verifies that their total equals s raised to 3s. Observations fix decoder bits on j distinct endpoint states. Contradictions contribute zero, and compatible tables have 2 raised to s−j decoders. An uncovered endpoint splits this mass equally. The reader checks fresh and repeated event probabilities and contradictory observations against explicit identities.

Separate runs receive the 16-row or 32-row transcript and unlabelled queries. No device, decoder, law, seed or evaluation bit is supplied. The matching-law diagnostic chooses the corresponding posterior after both sizes have been evaluated. Giving the law to a diagnostic is privileged. The mixture rule instead gives both sizes equal prior probability on every case, dividing each size's bin counts by its total number of table-decoder pairs before combining them.

| Law | Paid | Matching-law expected ceiling | Goals admitting either bit | Mixture hits | Merge hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| iid3 | 16 | 90.13% | 519 | 682 | 670 |
| iid3 | 32 | 98.42% | 129 | 739 | 739 |
| iid4 | 16 | 85.78% | 752 | 671 | 678 |
| iid4 | 32 | 93.53% | 592 | 735 | 733 |
| Copy | 16 | — | — | 680 | 665 |
| Copy | 32 | — | — | 727 | 729 |

Each row covers 768 evaluation bits. Merge uses the corresponding fresh graph. The posterior vote independently selects the more likely bit for each requested word. It can exceed the restrictions of a single exported graph. For a correct prior and independent design randomness, its mean conditional probability of success bounds the expected accuracy of every decision based on that transcript. A realized finite test can score higher. The fixed seeds serve reproduction only. No claim treats their publicly recoverable values as extra inference inputs. These diagnostics cannot establish learning or an advantage over a conventional method.
