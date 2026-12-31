# Training replay for the local expression writer

The [checker](train_check.py) takes the directory containing `practice/` and `train-{live,parity,single,shifted}/`. It requires the practice index and 500 blocks, plus each run's lock and steps. Local checkpoint and optimizer files are optional. From the evidence directory, after extracting the records or reproducing practice, run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest rollup.review.test_train_check
python -B -m rollup.review.train_check rollup/.cache | cmp - rollup/review/train_check.json
```

## What was reproduced

All 10,000 attempts stayed in order. The same 320,000 practice purchases supplied the four histories. Of the verified solutions 562 were atomic. The other 9,438 supplied slates. The first 100 and 1,000 attempts supplied 97 and 944 slates. The feature tensor uses 16 visible logs and their tick replies. Verified status and availability of a substitution site determine eligibility. The eligible subset is therefore outcome-dependent. The rewards come from the later 16 logs on these same tasks. The [separate practice check](../practice_check.md) covers recovery and interventions.

The new optimization loop regenerated all inputs, verified each complete block digest and charge count, and replayed the three distinct objectives. It shares PyTorch, the supplied Writer class, its feature implementation and Adam. It reconstructed the loss, clipping, updates, snapshot keys and interruptions separately. After block 5 it reloaded the live model and optimizer in memory. The complete interrupted history matched both saved live and saved uninterrupted histories, one step at a time. All 2,000 logged losses, unclipped gradient norms, eligibility counts and model hashes matched. The local run also matched all 16 saved parameter sets and four terminal optimizer states exactly.

| Training run | Updates | Norm above 2 | Logged CPU seconds |
| --- | ---: | ---: | ---: |
| Live | 500 | 323 | 43.82 |
| Uninterrupted | 500 | 323 | 47.42 |
| No messages | 500 | 264 | 33.25 |
| Shifted rewards | 500 | 1 | 50.56 |

The six routing and GRU tensors received no Adam updates in the no-message control. The shifted control shares eligibility and features and uses a one-partition rotation for the reward. Each objective weights the 135 outcomes by softmax of hit counts divided by four.

## Independent arithmetic and limits

At each checkpoint the checker selected the first and last eligible slates of block 0, 5, 50 or 499 respectively. These are arithmetic probes on practice. A separate NumPy implementation evaluated all action trajectories, statistics, incidence, channel averages, GRU gates, logits and loss. Commutative operands enter as their **mean** and absolute difference. On the 24 model and slate combinations the largest feature discrepancy was below 1.2 × 10⁻⁷. Using common double-precision input features, the largest logit discrepancy was below 8 × 10⁻¹⁵. Ten central differences on the first eligible slate of block 50 agreed with autograd to 10⁻⁹, including the route and GRU in both message models. Removing site identity, formula, unneeded metadata and fresh trajectories preserved all sampled inputs and targets. Negating visible replies preserved features. These checks address the code path and provide no guarantee of process isolation or useful synthesis on new systems.

The [receipt](train_check.json) includes totals of recorded block CPU and wall durations, plus peak memory high-water marks. Timers include block reading, feature computation, optimization and model hashing. They exclude setup, checkpoint writes, shutdown, interruptions and separate practice generation. The checker verifies numeric ranges and high-water monotonicity within each process. It cannot independently recover historical clocks. A rerun can produce different timing fields. Exact parameter replay depends on the numerical runtime. No pilot grade enters this check.
