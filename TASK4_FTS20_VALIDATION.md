# FTS20 candidate validation

Baseline: fts19 e2a27546259405c2c6a142e8f1176d0f760ae675, user-reported official score48.221. No official fts20 score is available.

One production change: compare a16-byte binary retrieval-key prefix using two unaligned-safe builtin memcpy loads and unsigned big-endian word comparisons. Preserve special-value fallback, arbitrary lengths and length tie-breaking. No benchmark, data, scoring or build flags changed.

27 native tests passed, including98304 fixed-width byte-position/alignment/length oracle comparisons. Eight fresh default benchmark/SQL differential runs in ABBA BAAB order all passed. Large-corpus ranking/boolean/errors, concurrent DDL, mutation/restart,4800 concurrent tokenizations per binary and140 same-index pagination checks passed.

All9 core mean times are lower locally. Strict all-parameter improvement is NOT established: BENG index build median is0.04% slower (0.0005sec), SELECT1 mean6.14% slower. Baseline first build includes a long DDL stall; do not treat large mean index gains as a stable optimization effect. Environment noise affects unchanged tokenization and SQL paths. No guarantee of50 points or universally lower times.

| Metric | Mean change % | Median change % |
|---|---:|---:|
| build_ik_all_sec | -49.908 | -2.802 |
| build_ik_content_sec | -24.513 | -6.093 |
| build_beng_en_sec | -5.887 | 0.038 |
| tokenize_ik_avg_ms | -12.763 | -9.447 |
| tokenize_beng_avg_ms | -9.667 | -15.394 |
| query_cn_avg_ms | -15.877 | -7.876 |
| query_beng_avg_ms | -20.490 | -7.738 |
| query_mixed_avg_ms | -7.707 | -10.675 |
| query_limit_avg_ms | -6.109 | -8.457 |
| raw_load_sec | -40.262 | -0.867 |
| select1_avg_ms | 6.140 | 6.794 |

The first trial (non-ASCII first-weight stopword rejection) passed26 native tests and8 complete SQL differentials but failed performance selection; it was reverted. Its complete raw measurements remain in validation_fts20.json. The selected candidate changes only the binary ID comparator and adds an independent regression oracle. All timing samples, including slow baselines, are retained.

Files and results are stored on E:. User operates the official submission UI. Preserve the official48.221-point fts19 branch.
