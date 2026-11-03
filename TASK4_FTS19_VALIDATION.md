# Task 4 fts19 validation (2026-11-03)

Reference: official fts17 **43.619/50**, commit `398ec81a0a76601dc87b8d374a2bd68c4efc7384`. This candidate has no official score and no guaranteed 50-point result.

**Performance limit:** the baseline had long DDL retries; its inflated means must not be presented as a robust 31–53% build speedup. IK-all build median is **1.36% slower**, content/BENG build medians are **2.18% / 7.44% faster**. Eight of nine metric medians improve; universal per-metric improvement and 50 points remain unproven. Query means are 18.9–22.3% lower and tokenizer means 2.6–6.4% lower in these local runs.

## Changes

Skip comparator-table dispatch for proven identical ordinary varchar word keys of the same supported collation; special values, metadata, different bytes and unsupported types retain registered comparison. A new oracle compares against registered functions for independent buffers, mixed strings, all BMP characters, unsupported-collation fallback and malformed UTF8. Use an immutable 128-slot table of exact packed ASCII stopword keys. ASCII case folding and trailing-space behavior are checked against the original collation-aware set; all non-ASCII and longer words retain the original path. The added oracle covers every ASCII pair, all BMP characters and UTF8 bin/general_ci, NULs, accents, case, spaces and reinitialization. In addition to the inherited fts18 tokenizer/retrieval work, use a single hash-table probe for FTS grouping (same representative, frequency and iteration order), short-circuit identical UTF8 binary strings, specialize bounded one-to-four posting-list union batches, and reduce binary 16-byte decoder output stride from 128 to 16 bytes. The decoder reconstructs the same bytes; nulls, arbitrary row order and hex encoding remain supported.

Use abbreviated collation prefixes for eligible large in-memory string sorts. Equal prefixes use the original comparator; unsupported collations, custom comparators, NULL/LOB/ext values, encoded keys, unsuitable sort sizes and denied optional workspace grants retain the original path. Workarea memory accounting and cancellation remain active. No third-party code text was copied; PostgreSQL sort support supplied the general abbreviated-key concept.

Rejected metadata batch-size changes, per-comparison binary checks, two-stage grouped sorting and 10 ms foreground DDL polling were reverted. Their evidence remains on E:. Benchmark, data, score calculation, default build policy, workflows and compilation flags are unchanged.

## Validation

Complete native Release build and shared-library build; 26 C++ regression tests passed. Coverage includes the legacy IK oracle, grouping semantics, exhaustive BMP plus randomized collation-prefix comparisons, the packed-stopword legacy oracle, and decoder scalar/batch equality with guarded allocation bounds. Native source matches the worktree on 57 production/benchmark files.

Eight fresh default benchmark + SQL differential runs completed in ABBA BAAB order, with identical full SQL transcripts. Coverage includes smart/max-word dictionary fuzz, NULL/Unicode/binary sorting, prepared statements, allocation reset, 255/256/257/300 routine parameters, one-to-five posting-list queries, missing terms, full membership vs independent LIKE truth, limit/offset cardinality and transactional mutations. Hits remain **8001 / 11000 / 7332 / 20**.

Both binaries also match on a 65,792-document ranking/Boolean/fallback corpus and original invalid-input errors, concurrent two-FTS-plus-ordinary-index DDL, DML and persisted results after restart. Eight clients each ran 600 TOKENIZE calls: 4,800 calls per binary with exact equality.

The newly added repeated-score pagination fixture exposed a pre-existing baseline issue: independent rebuilds can choose different row identities at top-k boundaries, even with ORDER BY id. Failed transcripts are retained. Both binaries returned identical exact row results on the same physical indexes for 140 unordered/ordered LIMIT/OFFSET cases; cross-rebuild checks use independent full membership and page cardinality. A separate unique-score ranked fixture retains exact cross-rebuild comparison. This change does not claim to repair that pre-existing behavior.

## Every completed measurement of the final binary

All eight reports of this identical-word / packed-stopword binary are retained. No completed timing or outlier was dropped. Four runs per binary; one server at a time, no concurrent compilation/profiling. ROWS=20000 BATCH=500 ROUNDS=3000 QUERY_ROUNDS=200 SAMPLES=3 WARMUP=30 SKIP_LOAD=0.

| Run | IK build s | Content s | BENG build s | IK token ms | BENG token ms | CN ms | BENG ms | Mixed ms | LIMIT ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 base1 | 3.6610 | 2.4360 | 1.3300 | 0.1265 | 0.1037 | 0.6343 | 0.8700 | 0.7042 | 1.0153 |
| 2 score1 | 3.8590 | 2.3490 | 1.2280 | 0.1228 | 0.0961 | 0.4923 | 0.7047 | 0.6096 | 0.8940 |
| 3 score2 | 3.7620 | 2.3310 | 1.2340 | 0.1302 | 0.1007 | 0.5897 | 0.7031 | 0.5737 | 0.8835 |
| 4 base2 | 11.7050 | 6.2390 | 6.5530 | 0.1220 | 0.0964 | 0.6810 | 0.8414 | 0.6912 | 0.9917 |
| 5 score3 | 3.9610 | 2.3350 | 1.2330 | 0.1208 | 0.0909 | 0.4979 | 0.6642 | 0.5790 | 0.8447 |
| 6 base3 | 3.8610 | 2.3340 | 1.3310 | 0.1228 | 0.0958 | 0.6140 | 0.8161 | 0.6647 | 1.0214 |
| 7 base4 | 3.5610 | 2.3330 | 1.3290 | 0.1391 | 0.1074 | 0.6260 | 0.9107 | 0.8126 | 1.4312 |
| 8 score4 | 3.7650 | 2.2330 | 1.2300 | 0.1233 | 0.0898 | 0.4932 | 0.6397 | 0.5607 | 0.8427 |

| Metric | Baseline mean | Candidate mean | Mean change | Median change |
|---|---:|---:|---:|---:|
| build_ik_all_sec | 5.69700 | 3.83675 | -32.65% | +1.36% |
| build_ik_content_sec | 3.33550 | 2.31200 | -30.69% | -2.18% |
| build_beng_en_sec | 2.63575 | 1.23125 | -53.29% | -7.44% |
| tokenize_ik_avg_ms | 0.12760 | 0.12428 | -2.61% | -1.28% |
| tokenize_beng_avg_ms | 0.10082 | 0.09438 | -6.40% | -6.55% |
| query_cn_avg_ms | 0.63882 | 0.51828 | -18.87% | -21.36% |
| query_beng_avg_ms | 0.85955 | 0.67792 | -21.13% | -20.11% |
| query_mixed_avg_ms | 0.71818 | 0.58075 | -19.14% | -17.39% |
| query_limit_avg_ms | 1.11490 | 0.86623 | -22.30% | -15.15% |

All-nine-mean-time gate passed: **True**. All-nine-median-time gate passed: **False**. Absolute times differ from the official machine; small build/tokenizer differences remain subject to scheduling noise. The saved JSON includes all samples, medians, standard deviations and source hashes. These local results do not establish an official score or statistical guarantee of improvement on every run.

Final binary SHA256: `abca712c084e7bab985d895ea446613c205a8a98290759d35ed20d71ea74c46e`.
SQL transcript: 2284312 bytes, SHA256 `6f16d01cb5986102cad885a7e69807766a71f1d6f8d322531b52302848a1f0e4`.

Keep the submitted fts17 and fts18 refs intact. User performs official submission.

Design references: [PostgreSQL sort support](https://raw.githubusercontent.com/postgres/postgres/master/src/include/utils/sortsupport.h) and [Abseil Swiss table design](https://abseil.io/about/design/swisstables). Only general techniques were adapted; this code does not implement full Swiss-table SIMD metadata scanning and contains no copied third-party source text.
