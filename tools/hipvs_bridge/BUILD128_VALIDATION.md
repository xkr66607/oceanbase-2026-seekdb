# Narrower CAGRA construction candidate

Subsequent user feedback reported18.908 points, build2.754x/query1.581x and
gatespass after submitting build128. The historical reference measurements
below remain CUDA-only. See `FINAL_SPRINT_VALIDATION.md` for the next
candidate; the official feedback does not validate that newer revision.

This is a candidate for official evaluation, not an AMD gate-pass or a score
claim. The user reported 12.991 points, build1.731x/query1.591x/gatespass.
The latest pushed parent is `2563e7685b02b1940f0ae9a8daa6b54065c12dc9`;
the screenshot does not contain its commit, so that association is inferred.
That parent's branch is retained unchanged.

## Implementation

Use the existing vendor CAGRA/NN-Descent implementation through the fixed C API:

- Reduce `intermediate_graph_degree` from256 to128. The final searchable graph
  keeps128 neighbors. Reducing the draft graph reduces construction work and
  temporary storage without changing the final graph allocation or snapshot format.
- Retain12 NN-Descent iterations for dimensions<=128,32 for larger dimensions.
  Retain FP32 L2 inputs, MULTI_CTA, search_width4 and workspace/error handling.
- For dimensions<=128 start the query budget at384 and double until>=3*k.
  For larger dimensions retain the parent's512 minimum and>=8*k coverage.
  These budgets are multiples of32 accepted by MULTI_CTA. Respect a larger
  vendor default. Reset all query settings every call as before.

The existing guard `topk <= SIZE_MAX/16` also bounds the changed low-dimensional
budget calculation: when doubling is needed its result is less than6*k;
the minimum384 is representable. No interface,
snapshot layout, SQL implementation or external library is changed.

Vendor sources:
[fixed hipVS C API conversion](https://github.com/AMD-Ecosystem/hipVS/blob/f96a663d0a4441d6f5344bd3ef552b71ae7b370b/cpp/src/neighbors/cagra_c.cpp),
[fixed MULTI_CTA implementation](https://github.com/AMD-Ecosystem/hipVS/blob/f96a663d0a4441d6f5344bd3ef552b71ae7b370b/cpp/src/neighbors/detail/cagra/search_multi_cta.cuh),
[NVIDIA CAGRA configuration guide](https://docs.nvidia.com/cuvs/user-guide/api-guides/indexing-guide/cagra).

## CUDA reference screening

Hardware: NVIDIA RTX4070 Laptop8GB, cuVS25.10. These are not AMD or SQL
benchmarks. Every corpus has250000 rows. The main screen uses1024 held-out
queries per distribution and exact float64 L2 ground truth; every search is
an individual call. Paired parent builds run before and after the alternatives.

With the parent's query parameters, narrowing the draft graph to128 gave:

| Distribution | Construction acceleration vs paired parent | Minimum recall delta across k10/k100 |
|---|---:|---:|
| Public SIFT128 | 2.103x | 0.000000 |
| Sphere256 | 1.673x | -0.000391 |
| Gaussian256 | 1.738x | +0.032334 |
| Anisotropic256 | 1.667x | +0.000977 |
| Overlapping clusters256 | 1.661x | +0.000488 |

These ratios exclude SQL overhead. The sphere proxy's parent and candidate
Top10 recall are below0.90; the experiment checks degradation against the
parent, not the official absolute gate. No proxy result establishes hidden
recall or relative recall against the actual frozen official baseline.

Lowering NN iterations to16/12 lost too much Top10 recall on Sphere256 and was
rejected. Lowering the low-dimensional search budget to256 passed SIFT but
lost more than0.005 recall on additional Sphere128/Gaussian128 corpora and was
also rejected. The final384 budget was tested on both additional distributions
with512 independent queries each. Its minimum relative recall delta was
+0.042969/+0.054355, respectively. This prevents selecting that parameter from
the public SIFT test alone.

Raw records, platform labels and final C bridge checks are saved in
`build128_reference_results.json`.

The final C bridge was compiled against the genuine cuVS C API. Its direct
SIFT250k benchmark used4096 independent queries for each k, repeated3 times:

| C bridge configuration | Build time | Recall10 | Recall100 |
|---|---:|---:|---:|
| Parent before | 8.2157s | 0.99997559 | 0.99925781 |
| Final128 / low-dimensional budget384 | 3.7275s | 1.00000000 | 0.99994385 |
| Parent after | 7.96s | 0.99985352 | 0.99925049 |

Query throughput is about6-7% lower than the paired parent in this direct
CUDA test. Retaining the512 query budget was slower still; the rejected256
budget was faster but failed the additional recall screen. All measured
queries were below100ms. Snapshot recall on128 restored queries was1.0.
Variable batch/k, optional distances, concurrent callers, invalid-call
recovery, independent-process snapshot reload and wrong-shape rejection
also passed using the final bridge. These are runtime checks, not mocks.

Reproduce the build screen with a CUDA
Python environment containing NumPy, CuPy, cuVS25.10 and compatible CUDA
runtime/NVRTC libraries:

```bash
python tools/hipvs_bridge/reference_build_sweep.py --data /path/to/sift-npy \
  --aggressive --queries 1024 --seed 202611033 --output build-screen.json
python tools/hipvs_bridge/reference_build_sweep.py --data /path/to/sift-npy \
  --lowdim-budget --test-budget 384 --queries 512 --seed 202611034 \
  --distributions sphere128 gaussian128 --output query-screen.json
```

The SIFT arrays can be prepared with the existing
`bench_bridge.py --prepare-sift` command.

AMD runtime, complete SQL construction/query speed, GPU peak-memory gates and
official hidden data for this candidate remain unverified. Construction is
the scoring target; individual query timings may regress on another device.
Twenty points and improvement over the official12.991 result are not promised.
