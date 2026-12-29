# Selective reuse improves five-measurement learning, but the full-data comparison fails

[Plan frozen at 5e921aa](probe_plan.md) · [Inference](probe.cjs) · [Caller](probe_panel.cjs) · [Paired results](probe_results.json) · [Audit](probe_audit.json)

Across 96 new synthetic histories, eight preceding problems were sufficient to identify the two terms with repeated absolute coefficient values in all 96 histories. The variable signs, coefficients, wiring and unseen switch locations still have to be inferred. The learner never receives a flag indicating whether the relation still holds.

* On the original distribution with five new measurements the adaptive model cut mean deployment error from .04922 to .03067 versus learned Gaussian scales. The paired gain was .01855 [.00608, .03480]. Against quadratic ridge the gain was .04793 [.02206, .08033]. Fix both sets of purchased points to those of the Gaussian control and the gain persists at .02050 [.00978, .03392]. Reuse of structure passed. The adaptive choice of points itself did not pass.
* On shifted twins with eight probes, posterior mass favored abandoning the sign constraints in 96/96 cases, versus 0/96 unchanged. The adaptive model reduced mean error from .18141 with rigid reuse to .02326, a gain of .15814 [.12067, .20353]. It did not reliably beat flexible Gaussian shrinkage (.02699). The change is large by design. Keeping the same broad variance prior while dropping sign constraints is the only available repair.
* **Reject the planned savings claim.** At five probes without shift the excess over the original 128 observations was .01532 [.00432, .03011], exceeding the .01 allowance. Eight probes on both populations would meet that margin here, an exploratory observation. The Gaussian control also does well at eight. The full comparison uses a different design.

### Original coefficient distribution

| Method | Probes | Component MSE | Mean deployment | Last deployment | Refit at 32 | Last MSE ≤ .01 |
|---|---:|---:|---:|---:|---:|---:|
| Learned scales | 5 | 0.00869 | 0.04922 | 0.02402 | 0.02005 | 66/96 |
| Quadratic ridge | 5 | 0.01269 | 0.07860 | 0.02798 | 0.02545 | 54/96 |
| Adaptive | 5 | 0.00136 | 0.03067 | 0.01539 | 0.01113 | 83/96 |
| Rigid | 5 | 0.00056 | 0.02014 | 0.00918 | 0.00846 | 85/96 |
| Adaptive on scale probes | 5 | 0.00420 | 0.02948 | 0.01242 | 0.01165 | 79/96 |
| Adaptive on both fixed sets | 5 | 0.00420 | 0.02872 | 0.01220 | 0.01243 | 80/96 |
| Learned scales | 8 | 0.00052 | 0.01494 | 0.00863 | 0.00664 | 87/96 |
| Quadratic ridge | 8 | 0.00114 | 0.02204 | 0.01159 | 0.01099 | 85/96 |
| Adaptive | 8 | 0.00030 | 0.01937 | 0.00860 | 0.00625 | 87/96 |
| Rigid | 8 | 0.00034 | 0.01639 | 0.00499 | 0.00473 | 88/96 |
| Adaptive on scale probes | 8 | 0.00036 | 0.01573 | 0.00557 | 0.00527 | 86/96 |
| Adaptive on both fixed sets | 8 | 0.00036 | 0.01525 | 0.00747 | 0.00551 | 88/96 |
| Original selection | 128 | 0.00005 | 0.01535 | 0.00700 | 0.00500 | 89/96 |

### Changed coefficient magnitudes

| Method | Probes | Component MSE | Mean deployment | Last deployment | Refit at 32 | Last MSE ≤ .01 |
|---|---:|---:|---:|---:|---:|---:|
| Learned scales | 5 | 0.00876 | 0.04518 | 0.03334 | 0.02893 | 65/96 |
| Quadratic ridge | 5 | 0.01295 | 0.06024 | 0.02984 | 0.02809 | 40/96 |
| Adaptive | 5 | 0.00518 | 0.04511 | 0.01870 | 0.01744 | 65/96 |
| Rigid | 5 | 0.27545 | 0.24284 | 0.16233 | 0.13865 | 14/96 |
| Adaptive on scale probes | 5 | 0.00892 | 0.04518 | 0.03333 | 0.02894 | 65/96 |
| Adaptive on both fixed sets | 5 | 0.00892 | 0.04519 | 0.03334 | 0.02894 | 65/96 |
| Learned scales | 8 | 0.00051 | 0.02699 | 0.01205 | 0.01084 | 81/96 |
| Quadratic ridge | 8 | 0.00119 | 0.02612 | 0.01480 | 0.01405 | 80/96 |
| Adaptive | 8 | 0.00057 | 0.02326 | 0.00985 | 0.00916 | 83/96 |
| Rigid | 8 | 0.10467 | 0.18141 | 0.12081 | 0.11060 | 15/96 |
| Adaptive on scale probes | 8 | 0.00051 | 0.02699 | 0.01205 | 0.01084 | 81/96 |
| Adaptive on both fixed sets | 8 | 0.00051 | 0.02699 | 0.01205 | 0.01084 | 81/96 |
| Original selection | 128 | 0.00005 | 0.02284 | 0.01178 | 0.01053 | 83/96 |

Each graph is executed and freshly refit after 8 through 12 composition rows. Mean deployment averages those five grades on 96 hidden inputs. Component MSE is integrated on the noiseless input square. All strategies still pay 128 switch measurements and the eight original observations before four composition purchases. Thus five probes mean 145 current observations at final deployment versus 268 originally, plus 2,144 prior measurements in both cases. These are paired experimental conditions. We did not show when prior work amortizes. Summed elapsed time under concurrency was 654 seconds for donor preparation, 107 for memory and switch setup, 685 for both recipients and all comparisons. This excludes pilots and checks. The adaptive mixture takes extra computation per probe.

## What failed downstream

[Diagnostic swaps](probe_decomposition.json) cross the 128-measurement and short component estimates with each other's chosen graphs and composition purchases. Average over both substitution orders. On the unchanged distribution at five probes, .00209 of the .01532 excess follows the component estimate directly and .01323 follows decisions including purchases. Five histories account for .01316 of mean excess. At 32 identical fitting rows, .00472 of the .00614 gap still follows the chosen graphs. With the true graph supplied to both on the short buyer's rows, the mean deployment gap is .00206. On changed twins the five-probe decision term is .01822 out of .02228. The estimates also influence the decisions, so this decomposition does not identify independent causes.

The buyer in pursue.cjs scores all graph fits using a single set of coefficients. Different plausible fits could favor different graphs. Test whether integrating over that uncertainty improves selection while keeping the final executable and label counts fixed.

## Verification

Run node probe_check.cjs on probe_0.jsonl through probe_23.jsonl in numerical order into probe_check.jsonl, then python audit_probe.py. [Checker](probe_check.cjs) reconstructed replies, replayed both adaptive budgets using the earlier graph compiler, verified identical fixed purchases, integrated squared error by quadrature and rescored cold fits. [Audit](audit_probe.py) recomputed all paired contrasts. The 62,016 numerical checks differed by less than 1.8e−15. The checker shares simulation and component inference routines. Run [probe_cross.cjs](probe_cross.cjs) on the same files into probe_cross.jsonl, then [probe_decompose.py](probe_decompose.py) for the exploratory swaps. All results are synthetic, with engineered priors and a fixed graph grammar.
