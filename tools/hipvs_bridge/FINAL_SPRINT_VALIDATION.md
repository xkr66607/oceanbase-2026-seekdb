# High-dimensional construction sprint

The user reported **18.908 points**, build2.754x/query1.581x/gatespass after
submitting the last delivered `amd-cagra-build128` candidate
(`58ec6a560f66c649cd3ba0b20c97e969d33cb393`). The screenshot does not show its
commit. That branch remains unchanged. This revision is a new candidate;
it has no official AMD result.

At the supplied score thresholds, full construction points require3.0x and
full query points require1.5x. The reported construction factor needs another
8.93% to reach3.0x. Local bridge acceleration cannot be substituted for this
end-to-end SQL measurement.

## Runtime change

The final graph degree128, intermediate degree128, FP32 input/L2 search,
MULTI_CTA, search_width4, workspace management, SQL integration and snapshot
format remain those of build128. The low-dimensional path retains12 build
iterations and its384 query minimum with>=3*k coverage.

For dimension>128, reduce the NN-Descent iteration limit32 to16. Compute the
parent's search budget, add one eighth and apply a640 minimum. Thus k10 uses
640 instead of512 and k100 uses1152 instead of1024. Larger requests follow
the same general rule. Respect a larger vendor default and reset parameters
each call. All these high-dimensional budgets are multiples of64.

Tighten the existing unrepresentable-topk guard fromSIZE_MAX/16 toSIZE_MAX/32:
before the increment the rounded high-dimensional budget is less than16*k
when rounding is needed; afterward it is less than18*k. Small budgets are
bounded by the640 minimum. This prevents the new arithmetic from overflowing.

The fixed vendor C API implements these controls:
[hipVS parameter conversion](https://github.com/AMD-Ecosystem/hipVS/blob/f96a663d0a4441d6f5344bd3ef552b71ae7b370b/cpp/src/neighbors/cagra_c.cpp),
[MULTI_CTA search](https://github.com/AMD-Ecosystem/hipVS/blob/f96a663d0a4441d6f5344bd3ef552b71ae7b370b/cpp/src/neighbors/detail/cagra/search_multi_cta.cuh).
No vendor source or evaluator is changed.

## Validation scope

`final_sprint_reference_results.json` contains raw measurements, source hash,
paired controls and a computed summary. The reference platform is NVIDIA
RTX4070 Laptop8GB / cuVS25.10, **not AMD hipVS**.

The final reference experiment uses four independent250000-row corpora:
unit sphere, Gaussian, anisotropic Gaussian and overlapping clusters, all
dimension256. Each has1024 held-out queries and float64 exact L2 truth.
Searches are individual calls for k10 and k100. The parent is measured before
and after the candidate. Recall deltas compare against the better of both
parent recalls; these are conservative reference screens, not official gates.

The final reference screen gave construction ratios1.480x/1.391x/1.429x/
1.386x for sphere/Gaussian/anisotropic/clusters, respectively. Its worst
recall delta across all eight measurements was-0.00079102.

The real compiled C bridge is additionally exercised using the public
SIFT250k corpus with4096 independent queries per k, three repetitions, and a
separate256-dimensional sphere corpus. Tests cover varying batch/k, optional
distances, concurrent callers, invalid-call recovery, independent-process
snapshot reload and wrong-shape rejection. The workspace test also runs with
dimension256 to exercise the larger query budgets.

In the direct C API sphere test, paired parent builds took6.6890s and6.7534s;
the candidate took4.7164s (1.425x faster than their mean). Candidate
Recall10/100 was0.93613281/0.96841797, versus paired parent best values
0.90273438/0.96417969. Combined query throughput was about6-7% lower in this
CUDA test. Public SIFT candidate Recall10/100 was1.0/0.99995361. All measured
queries stayed below100ms in these runs. These are bridge-only measurements.

The lower query floor576 had insufficient Top10 margin on one independent
Gaussian run and was rejected. Lower-dimensional iteration reductions were
also screened and excluded from the final revision. The experimental host
mapping, persistent GPU kernel, allocator and resident-worker changes are
not part of this candidate.

Reproduce the final reference screen with NumPy, CuPy, cuVS25.10 and matching
CUDA runtime/NVRTC dependencies:

```bash
python tools/hipvs_bridge/reference_sprint_sweep.py --queries 1024 \
  --seed 202611043 --output sprint-reference.json
```

AMD execution, complete SQL performance, actual frozen-baseline recall
deltas, GPU peak-memory gates and the final competition score remain
unverified. The tests do not guarantee20 points, faster official query
throughput or a1.4x end-to-end improvement.
