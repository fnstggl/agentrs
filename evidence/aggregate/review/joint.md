# Checking paired edits and anticipated readouts

The [reader](joint.py) audits the [second intervention](../anticipate.md) on the integrated buyer. It uses the original observations, the regenerated transfer and anticipation logs, the parameter checkpoints and the earlier [selection receipt](selection.json). Run from the evidence directory with those caches present.

```sh
python -B -m aggregate.review.joint aggregate/.cache | cmp - aggregate/review/joint.json
```

## Arithmetic and coverage

* The 240 model and case records matched their source and network keys. The two starting graphs in each matched the [previously replayed editor](selection.md). The reader recomputed the device, every paid reply and prefix commitment, both proxy prediction hashes, imaginary requests and scoring inputs. The early calculation used only the first 16 replies. No imaginary request coincided with a purchase. Proxy and scoring words were disjoint.
* Across all 80 devices the reader reconstructed the Gaussian mixture from finite population second moments, likelihood weights and conditional linear solves. The between-law covariance exceeded 10⁻¹⁰ in at least one entry on 58 devices. All 16 cases with different replies at the same final mask excluded both memoryless laws. The code checked the supplied factors against both the reply covariance Σ including 0.05 I and the proxy by reply covariance C to 10⁻⁹.
* The alternative implementation eliminates one common weight under the sum-eight constraint. It adds columns by solving a scalar or two-dimensional Schur complement. For the full objective it differentiates predictions against raw imaginary replies. If B is that response, the additional loss is tr(B Σ Bᵀ) − 2 tr(B Cᵀ) + tr(C Σ⁻¹ Cᵀ). This uses no supplied whitening factors. It preserves the direction constraint because the eliminated weight absorbs every change to the others.
* Every ranking excluded the 16 current IDs and retained 16 new IDs before restoring the two removed IDs. All 15,360 ordered decisions matched, including 40,488,960 eligible single additions, 2,350,080 unordered pairs and 3,556 accepted changes. The reader checked the 10⁻⁹ incumbent rule, both recorded costs to 10⁻⁷ and the exact order of every shortlist. No tie was observed at the shortlist boundary.
* As a differential test, direct constrained fits covered every pair in both group-zero nonlinear cases across all four procedures and all three models, plus each selected full pair elsewhere. The 62,496 comparisons included 589,824 signed synthetic refits and 77,184 ordinary fits. For each covariance eigenvector, add or subtract four standard deviations to the imaginary replies and apply C Σ⁻¹ to that perturbation for the proxy targets. Equal weights over the 32 scenarios give the specified moments. Their mean loss matched the trace calculation within 10⁻⁷.
* The [earlier reader](selection.py) supplied independent D01 encoding, forward feature simulation and constrained head solves. All 960 byte digests and lengths matched. Direct simulation agreed with the shared batch VM at 2,088,960 packed output steps. All 1,680 grades matched, with unchanged early bytes at both caps. The 480 paired coding checks including the starts also passed.

## Effect on exact counts

Counts are out of 4,096 held words per law. Frozen uses the graph selected at 16 with a new readout at 32. The fresh procedure starts again using all 32 replies.

| Procedure | Select 16 | Select frozen | Store 16 | Store frozen |
| --- | ---: | ---: | ---: | ---: |
| Live starting graph | 1,400 | 1,497 | 1,431 | 1,463 |
| Live current | 1,409 | 1,460 | 1,479 | 1,520 |
| Live mean | 1,437 | 1,454 | 1,423 | 1,430 |
| Live full | 1,408 | 1,519 | 1,445 | 1,453 |
| Gaussian full | 1,394 | 1,496 | 1,452 | 1,438 |
| Shuffled full | 1,234 | 1,320 | 1,326 | 1,368 |

Against the live mean, full repaired 417 select errors and lost 352 at the frozen grade. On store it repaired 495 and lost 472. Against current, the frozen differences were +59 select and −67 store. Against Gaussian full they were +23 and +15. The live fresh procedure reached 1,728 select and 1,540 store. The [earlier expanded search](../report.json) reached 3,051 and 1,617 on these purchases.

The full calculation changed choices with mixed consequences. It did not consistently beat current editing or approach the strongest fresh select result. The objectives measure squared proxy losses, while grades use exact rounded counts. The shortlist is local and the predictive covariance is assumed. The [receipt](joint.json) includes other laws and paired effects. These are development comparisons from one history per learned procedure, with different starting graphs across models. They reuse the saved forward network and the D01 VM. The check does not establish calibrated uncertainty, original timing or isolation, or independently reproduce training and acquisition.
