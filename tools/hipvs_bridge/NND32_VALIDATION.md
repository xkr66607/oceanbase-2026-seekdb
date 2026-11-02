# AMD NN-Descent 32 iteration candidate

Historical results only. The official evaluator subsequently FAILED this
512-candidate version with `hidden250k:recall@100_baseline_delta` (score 0).
It is superseded by the query coverage repair documented in RECALL_REPAIR.md.

This candidate starts at the officially scored commit
`f4dcef1dfcbfa1208d1f3f97325e15108af0ad4a` (7.452 points). It retains the
original graph degrees 128/256, FP32 L2 distances, SQL interfaces, snapshot
format and C++ runtime. Changes in the bridge are:

- Bound NN-Descent construction to 32 iterations instead of 100.
- Select hipVS CAGRA MULTI_CTA search for the single-query workload.
- Initialize passive LLVM OpenMP waiting if the application supplies neither
  KMP_BLOCKTIME nor OMP_WAIT_POLICY.

The exact GPU-tested bridge SHA-256 is
`456ddcf242a3af3d33f8af5eb78df968705b0cd204c313f5dd65bef4b05f63b4`.
The source uses the competition's prebuilt, pinned hipVS C API; it does not
modify or rebuild hipVS. The complete seekdb C++ source is unchanged from the
frozen competition baseline and from the 7.452 point submission.

## Actual AMD execution, 2026-11-02

Hardware: gfx1100, 48 GiB VRAM, ROCm 7.2.4, official seekdb-hipvs image
`52772c38647ad71c4c65954f555b90c871e11370d2cebee5d86745105355816a`.
Results captured from the running notebook are in `nnd32_amd_results.json`.

| Bridge-only workload | Construction | Recall@10 | Recall@100 |
|---|---:|---:|---:|
| Public SIFT, 250000 x 128 | 8.5593 s | 0.9999268 | 0.9999658 |
| Independent synthetic, 250000 x 256 | 8.6685 s | 0.9999512 | 0.9987646 |

Each workload used 4096 individual query calls, two repetitions per top-k,
exact float64 ground truth recomputed for the exact corpus, distance/ID
integrity checks and serialize/free/deserialize/query. No measured query in
these candidate runs exceeded 100 ms. This is a record of these runs, not a
guarantee about future tail latency. The synthetic corpus is not Hidden250K.

The full frozen C++ source compiled with the official CMake flags. A real
seekdb process loaded the candidate bridge and passed SQL tests with 10000
rows each in dimensions 128 and 256: CREATE VECTOR INDEX, top-10/top-100
queries, noncontiguous 64-bit IDs, process shutdown and restart, persisted
GPU and CPU VSAG indexes, deletion and insertion. Both SQL tables achieved
Recall@10 and Recall@100 of 1.0 for 128 queries each.

The original scored bridge had previously measured 41.9792 s on SIFT and
161.9213 s on the synthetic corpus. Those measurements were made in earlier
runs; they are not a paired end-to-end SQL speedup measurement. The previous
passive-wait submission officially scored only 7.058 despite fast bridge
microbenchmarks. Official scoring must be determined by the evaluator.

## Reproduction

Use the official bridge build script and frozen seekdb build instructions.
Install development-only Python dependencies numpy, pymysql, pyarrow and
threadpoolctl outside the evaluated build. `bench_bridge.py --prepare-sift`
expects the public train.parquet/test.parquet in the specified data folder
and produces sift-base.npy, sift-query.npy and sift-gt.npy.

```bash
python tools/hipvs_bridge/bench_bridge.py \
  --library /work/libseekdb_cuvs_bridge.so \
  --base /work/data/sift-base.npy --query /work/data/sift-query.npy \
  --truth /work/data/sift-gt.npy --queries 4096 --repeats 2 --latencies \
  --snapshot /work/check.cagra --output /work/bridge-result.json

python tools/hipvs_bridge/validate_sql_lifecycle.py \
  --observer /work/seekdb/build_release/src/observer/seekdb \
  --library /work/libseekdb_cuvs_bridge.so --root /work/isolated-sql \
  --data /work/data --output /work/sql-result.json

python tools/hipvs_bridge/benchmark_sql_end_to_end.py \
  --observer /work/seekdb/build_release/src/observer/seekdb \
  --library /work/libseekdb_cuvs_bridge.so --root /work/isolated-e2e \
  --data /work/data --dataset sift --label candidate --queries 4096 \
  --output /work/e2e-result.json
```

Use fresh root directories and an unused local port. The scripts create their
own database/server and shut down only that server. The end-to-end script
asserts that the observer mapped the specified bridge and includes DDL plus
the first valid query in construction time; data import is excluded.

## Outstanding verification

The last 250K end-to-end SQL comparison, sampled GPU memory comparison and
rocprof results could not be retrieved after the original cloud instance was
released. A replacement instance developed Jupyter connection failures.
Those checks are not claimed as passed. The memory/hidden-data gates and
official score remain to be verified by the evaluator. No score is promised.
