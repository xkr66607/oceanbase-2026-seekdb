# Query coverage repair

Historical note: this file describes the original `f0113116a` repair, later
reported by the user as11.336 points with gates passing. A subsequent
dimension-aware revision was followed by a12.991-point screenshot (commit
not displayed). See `BUILD128_VALIDATION.md` for the current candidate and
its explicitly limited reference validation.

The official evaluator executed `212294dc9` successfully but rejected it for
`hidden250k:recall@100_baseline_delta`. Its earlier AMD proxy and SQL results
do not establish hidden-data quality. That submission scored zero.

This repair retains the same 32-iteration construction, graph degrees 128/256,
FP32 L2 and snapshot format. It expands search coverage with requested k:
`itopk = next_power_of_two(max(512, 8*k))`, or the vendor default if larger.
Top-10 still uses 512 and Top-100 now uses 1024. Parameters are reset each call,
including after larger-k calls. An overflow guard rejects unrepresentable
budgets before allocations. There is no dataset name/dimension detection,
judge detection, result caching, hardcoded answer or gate modification.

## Reference GPU experiments

These are NVIDIA RTX4070 Laptop / cuVS25.10 experiments, NOT AMD hipVS
measurements and NOT official gates. Use them for parameter screening only.
Each corpus has dimension256,512 held-out queries and independent float64
exact L2 truth. Search is called individually for every query, with k100.
The original configuration uses NN100, SINGLE_CTA and budget512.

On the difficult 250000-row unit-sphere corpus:

| Configuration | Recall@100 | Query time for 512 calls |
|---|---:|---:|
| Original configuration | 0.83306641 | 2.4780 s |
| NN32, MULTI_CTA, budget512 | 0.83195312 | 1.1039 s |
| NN32, MULTI_CTA, budget1024 | 0.96138672 | 1.1754 s |

The query times include Python/output handling and are not SQL or AMD speedup
claims. The repair also exceeded the corresponding original recall on four
100000-row corpora: unit sphere, Gaussian, anisotropic Gaussian and overlapping
clusters. Raw reports are `recall_repair_reference_100k.json` and
`recall_repair_reference_250k.json`.

The modified C bridge was compiled against the genuine NVIDIA cuVS C API.
Real GPU workspace/concurrent/batch/k/error-recovery and independent-process
snapshot tests exercise the bridge directly. This does not validate the
AMD-only OpenMP constructor, which is unchanged from the prior AMD-tested code.

Reproduce the reference experiment in a CUDA-enabled Python environment with
NumPy, CuPy and cuVS25.10 plus its CUDA runtime/NVRTC dependencies:

```bash
python tools/hipvs_bridge/reference_recall_sweep.py --rows 100000 \
  --queries 512 --output reference100k.json
python tools/hipvs_bridge/reference_recall_sweep.py --rows 250000 \
  --queries 512 --distributions sphere256 --output reference250k.json
```

AMD bridge runtime, complete SQL performance, relative GPU peak memory and
official hidden-data gates for this revision remain unverified. Larger
search budgets can reduce throughput. No official score or gate pass is
promised by these reference experiments. Subsequent official user reports
are noted above; they do not validate newer candidates.
