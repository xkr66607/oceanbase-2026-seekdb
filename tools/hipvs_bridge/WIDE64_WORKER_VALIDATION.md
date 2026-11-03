# Sparse CAGRA with a resident GPU thread

This candidate starts from `58ec6a560f66c649cd3ba0b20c97e969d33cb393`,
the version associated with the user's official **18.908 points,
build2.754x/query1.581x/gatespass** feedback. That branch is retained.
This revision has real AMD validation but has no official competition result.

## Change

Use the fixed hipVS CAGRA implementation with final/intermediate graph
degree64. Retain FP32 L2 inputs and NN-Descent limits12 for dimensions<=128,
32 otherwise. Set MULTI_CTA/search_width4, with a query budget equal to
`max(3072, round_up(32*k, 1024))`. Top10 uses3072 and Top100 uses4096.
This wider traversal compensates for the smaller graph. Respect a larger
vendor default and reset parameters on every call. The existing representability
guard becomes`SIZE_MAX/64` to bound both multiplication and rounding.

Each opaque bridge handle owns one32MB-stack pthread. Synchronous build,
load, search, save and free requests use a mutex/condition-variable FIFO on
that thread. Caller-owned tensors stay alive until completion; resource
destruction completes before the thread is joined. This avoids repeated HIP
thread initialization when the seekdb adapter creates a temporary pthread for
each query. Different indexes retain independent workers. The C ABI, SQL
integration and vendor serialization remain in use.

The fixed vendor implementations are
[CAGRA C API](https://github.com/AMD-Ecosystem/hipVS/blob/f96a663d0a4441d6f5344bd3ef552b71ae7b370b/cpp/src/neighbors/cagra_c.cpp)
and
[MULTI_CTA search](https://github.com/AMD-Ecosystem/hipVS/blob/f96a663d0a4441d6f5344bd3ef552b71ae7b370b/cpp/src/neighbors/detail/cagra/search_multi_cta.cuh).

## Actual AMD measurements

Hardware/runtime: gfx1100, ROCm7.2.4, fixed hipVS in the official
seekdb-hipvs image;16-core CPU quota. The full seekdb target compiled with
the unified competition command, traceOFF. The C++ runtime is unchanged from
the parent. Every SQL case verified the loaded bridge path in`/proc/maps`.

The table uses250000 rows and individual SQL queries, Top10 and Top100.
Construction includes`CREATE VECTOR INDEX` and the first valid query.
The parent column averages its before/after controls; all raw controls,
including outliers, are retained in`wide64_amd_results.json`.

| Corpus | Parent construction | Candidate construction | Parent QPS10/100 | Candidate QPS10/100 |
| --- | ---: | ---: | ---: | ---: |
| Public SIFT128,4096 probes | 7.1933s | 5.4797s | 220.43 / 204.55 | 1266.33 / 864.45 |
| Independent sphere256,1024 probes | 11.3543s | 10.5089s | 220.15 / 196.69 | 1297.75 / 805.03 |

Thus construction improved1.313x/1.080x and query throughput improved
4.09x–5.89x in these SQL runs. The0.4/0.6 weighted construction improvement
is1.168x. These local construction measurements do **not** establish a1.4x
SQL construction improvement or an official score.

Candidate SQL Recall10/100 was0.99997559/0.99997314 on SIFT and
0.99619141/0.99582031 on the independent256-dimensional corpus. No query
exceeded100ms in the final two SQL cases. One earlier parent high-dimensional
control had slow queries; its raw measurements are included.

The final SQL candidate runs followed the paired parent controls collected
in the first SQL series; they were not interleaved between fresh SQL parent
builds. The final standalone bridge tests did use new parent-before and
parent-after controls. Host load and clock variation can affect these ratios.

## Quality, lifecycle and resources

The final bridge was tested on public SIFT and six independent250K-row
corpora: sphere/Gaussian at128 dimensions and sphere/Gaussian/anisotropic/
overlapping-clusters at256 dimensions. Synthetic cases use1024 held-out
queries each, float64 exact L2 truth and three full repetitions of individual
calls per k. Each candidate was compared with both paired parent controls
and the original frozen C bridge at
`634888d9b037153fa143d2c913ba4b25503e1d62`. All fourteen final recall
comparisons had nonnegative deltas against the measured frozen controls.

The smaller1536 query floor passed comparison with the scored parent but
failed frozen-relative Top10 recall on both Gaussian corpora. It was excluded.
The3072 floor was validated on all seven corpora before selection.

Real AMD checks passed for changing batch/k, optional distances, concurrent
callers, invalid-call recovery, dimensions32/128/256, independent-process
snapshot reload and wrong-shape rejection. Complete SQL lifecycle checks
passed for128/256 dimensions, restart, deletion/insertion and CPU VSAG.

Separate20ms`hipMemGetInfo` sampling gave peak-device-use ratios0.903–0.918
against the measured frozen bridge. The largest final sampled peak was
731906048 bytes. Sampling can miss shorter peaks and does not replace the
official memory measurement. Final SQL peak RSS was about1.86/3.37GB.

`rocprofv3 --kernel-trace` captured594 GPU dispatches, including64 CAGRA
MULTI_CTA search-kernel dispatches. Profiling timings are excluded from the
performance table. The trace checksum and kernel counts are in the raw report.

The submitted LF source SHA256 is
`eb0660f84c1d6ecc0041264ec5f44a5275ceb29da87d1ebefd668855985b3b67`.
The main experiments used byte-identical code with CRLF endings; normalized
equality was checked. The LF file was separately rebuilt on AMD and passed
GPU workspace and independent-process persistence checks, then produced the
kernel trace.

## Reproduction

Use a full Git checkout in the official image. Development clients require
NumPy, PyMySQL and threadpoolctl. Provide public SIFT arrays and exact truth
computed on the selected250K corpus, not SIFT1M truth. The existing
`bench_bridge.py --prepare-sift` command can prepare these from the public
train/test parquet files.

```bash
AMD_CHECK=/workspace/amd-wide64-validation
python tools/hipvs_bridge/prepare_amd_wide64.py \
  --root "$AMD_CHECK" --sift-data /workspace/sift-data

(cd deps/init && DEP_CACHE_DIR=/opt/seekdb-deps-cache bash dep_create.sh)
cmake -S . -B build_release -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DOB_ENABLE_UNITY=ON -DOB_USE_LLD=ON \
  -DOB_BUILD_CUVS=ON -DOB_BUILD_CUVS_TRACE=OFF \
  -DCUVS_BRIDGE_LIB="$AMD_CHECK/worker64final/libseekdb_cuvs_bridge.so"
cmake --build build_release --target seekdb --parallel 8
python "$AMD_CHECK/validate_amd_wide64.py" --root "$AMD_CHECK"
```

Run on an otherwise idle GPU after compilation. The script creates dedicated
SQL test directories, generates independent synthetic data, obtains frozen
quality/resource controls, runs the bridge/lifecycle checks and fresh SQL
parent/candidate/parent cases. It writes raw JSON and logs and stops its own
test servers. Allow sufficient disk space for the disposable SQL instances.

The actual official Hidden250K, official resource gates and final score remain
unverified. The independent corpus is not a substitute for Hidden250K.
