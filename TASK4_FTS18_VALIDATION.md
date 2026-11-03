# Task 4 fts18 validation (2026-11-03)

Official reference: **fts17, 43.619/50**, commit `398ec81a0a76601dc87b8d374a2bd68c4efc7384`. This candidate has no official score or guaranteed 50-point result.

## Evidence and changes

Native fts17 profiles put 13.55% of BENG-query samples in binary ID comparison and 9.94% in posting union. The LIMIT profile put 8.47% in ID comparison and 4.43% in BM25 batch evaluation. The tokenizer profile exposed per-call IK chain hash nodes and JSON node allocation.

- Inline the existing exact binary comparator, document-ID getter and fixed-size independent copy, retaining null/extended/outrow/length/nonbinary behavior.
- Use a sorted inline array and monotone lookup cursor for IK arbitration. Preserve duplicate errors, smart/max-word choices and exact ordered output.
- Allocate DEFAULT TOKENIZE JSON string nodes in one arena-owned block, keeping the same word-map iteration order. ALL output and the generic allocator helper remain unchanged.
- Write dense BM25 evaluated flags once per batch. Keep the original loop for skipped/partial batches and the exact arithmetic order. Errors retain only the successfully evaluated prefix.

The fts17 build policy and metadata batching remain unchanged. A DOP2 experiment had a 25.800-second build and was rejected. Benchmark/scoring/input/baseline JSON/workflow/build flags are unchanged; no required work is skipped.

## Verification

- Complete Release executable/shared-library builds; **21 native tests passed**. A frozen fts17 IK oracle covers 640 cases, 48-chain growth, two UTF8 collations, both modes, ordered tokens and repeated-init errors. ID tests cover independent storage, self-assignment, strings through 40 bytes, integers, NULL and min/max sentinels.
- Four fresh default benchmarks in ABBA order, official hits **8001 / 11000 / 7332 / 20**. Exact SQL comparison covers scores/ranking/Boolean/LIMIT/OFFSET/prepared statements, real dictionary fuzz, collation/decoder cases and routine parameter batching boundaries.
- New SQL repeatedly alternates empty/small/1,500-unique-token arrays across prepared statement arena resets. NULL is explicitly UTF8-typed: an initial untyped NULL/IK fixture was rejected by baseline17 as binary charset, and corrected before the final comparison.
- Both binaries matched on 65,792-document ranking/Boolean/fallback and original invalid-input errors.
- Eight concurrent clients executed **4,800 TOKENIZE calls per binary** with exact output equality.
- Native and worktree bytes match on **55 production/benchmark files**. The packaging checkout still reports its old HEAD/dirty flag; source hashes establish identity.

Baseline binary SHA256: `fac8a3c7dd6e86992b0a8db3f2303b503e64746cd78fb12a253125f1b16dfb62`.
Candidate binary SHA256: `fa71120e167ffb011946e5c1e6a8bf72619154d0e2c071131526b08b80a989ee`.

Identical final SQL transcripts: **231584 bytes**, SHA256 `783ea7bf248c1977223de3568b7dcac35d00fdf6e3db460db8512921b514deb5`.

## Every final default run

One server at a time, no concurrent compilation/profiling. ROWS=20000 BATCH=500 ROUNDS=3000 QUERY_ROUNDS=200 SAMPLES=3 WARMUP=30 SKIP_LOAD=0.

| Run | IK build s | Content build s | BENG build s | IK token ms | BENG token ms | CN ms | BENG ms | Mixed ms | LIMIT ms | SELECT1 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| base1 | 4.1820 | 2.7370 | 1.4310 | 0.1621 | 0.1255 | 0.7688 | 1.0400 | 0.8546 | 1.2678 | 0.1015 |
| score1 | 4.3900 | 2.7390 | 1.5350 | 0.1682 | 0.1317 | 0.7559 | 0.9406 | 0.7794 | 1.1271 | 0.1791 |
| score2 | 4.1740 | 2.8400 | 1.5340 | 0.1720 | 0.1465 | 0.7707 | 0.9911 | 0.7825 | 1.1547 | 0.1083 |
| base2 | 4.2770 | 3.0500 | 1.6370 | 0.1983 | 0.1277 | 0.7895 | 1.0213 | 0.9254 | 1.2824 | 0.1028 |

| Metric | Baseline mean | Candidate mean | Time change |
|---|---:|---:|---:|
| build_ik_all_sec | 4.22950 | 4.28200 | +1.24% |
| build_ik_content_sec | 2.89350 | 2.78950 | -3.59% |
| build_beng_en_sec | 1.53400 | 1.53450 | +0.03% |
| tokenize_ik_avg_ms | 0.18020 | 0.17010 | -5.60% |
| tokenize_beng_avg_ms | 0.12660 | 0.13910 | +9.87% |
| query_cn_avg_ms | 0.77915 | 0.76330 | -2.03% |
| query_beng_avg_ms | 1.03065 | 0.96585 | -6.29% |
| query_mixed_avg_ms | 0.89000 | 0.78095 | -12.25% |
| query_limit_avg_ms | 1.27510 | 1.14090 | -10.52% |

## Same-index diagnostics

Steady ABBA results use medians of five samples after one warmup. Token workloads vary inputs across 10,000 documents in one statement; query samples run 400 statements. These diagnostics do not replace the official workload or score.

| Workload | Baseline mean median s | Candidate mean median s | Time change |
|---|---:|---:|---:|
| ik | 0.202886 | 0.201108 | -0.88% |
| beng | 0.062839 | 0.064250 | +2.25% |
| query_cn | 0.347941 | 0.331639 | -4.69% |
| query_beng | 0.441809 | 0.380890 | -13.79% |
| query_mixed | 0.364073 | 0.371483 | +2.04% |
| query_limit | 0.577891 | 0.609308 | +5.44% |

CPU ablation: 3,000 statements per workload after 100 warmups; process user+system CPU from `/proc/PID/stat`. V1 omits only the final ID getter/copy inlining. **The second baseline slowed markedly, so averaged CPU speedups would be misleading.** All CPU and wall samples are retained, without claiming a 15-26% confirmed CPU gain.

| Run | CN CPU s | BENG CPU s | Mixed CPU s | LIMIT CPU s |
|---|---:|---:|---:|---:|
| base1 | 2.400 | 2.850 | 2.380 | 4.120 |
| v1a | 2.540 | 2.970 | 2.360 | 4.590 |
| v2a | 2.750 | 2.800 | 2.560 | 4.120 |
| v2b | 2.300 | 3.500 | 2.430 | 4.000 |
| v1b | 3.330 | 3.080 | 2.770 | 4.010 |
| base2 | 3.540 | 4.280 | 3.860 | 6.810 |

## Limits and preservation

Four default-run means show query time reductions, but BENG token timing increased and same-index diagnostics vary. **All-nine-metric improvement and 50 points are not established.** Local machine scheduling and SQL round-trip behavior differ from the official service. Do not use the repository's older baseline JSON to claim full marks.

The official fts17 ref is preserved. `unittest/storage/fts/validation_fts18.json` retains every final run, preliminary V1 results, rejected DOP2 measurements, CPU ablation and source hashes. This remains a candidate for official evaluation, not a proven replacement with a higher official score.
