#!/usr/bin/env python3
"""Development SQL benchmark. Does not replace the organizer's GPU profiler/evaluator."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
import uuid


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--user', default='root')
    p.add_argument('--database', default='test')
    p.add_argument('--library', choices=['cuvs', 'vsag'], required=True)
    p.add_argument('--label', required=True)
    p.add_argument('--rows', type=int, default=10000)
    p.add_argument('--dim', type=int, default=128)
    p.add_argument('--nq', type=int, default=64)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--base-fvecs', type=Path)
    p.add_argument('--query-fvecs', type=Path)
    p.add_argument('--output', type=Path, required=True)
    return p.parse_args()


def main():
    args = arguments()
    import numpy as np
    import pymysql
    if args.rows < 256 or args.nq < 1 or args.dim < 1:
        raise ValueError('Require rows>=256, nq>=1, dim>=1')

    def fvecs(path, count):
        raw = np.fromfile(path, dtype='<i4')
        if not raw.size or raw[0] != args.dim or raw.size % (args.dim + 1):
            raise ValueError('Invalid fvecs dimensions or length')
        raw = raw.reshape(-1, args.dim + 1)
        if len(raw) < count or not np.all(raw[:, 0] == args.dim):
            raise ValueError('Too few vectors or inconsistent fvecs dimensions')
        return raw[:count, 1:].copy().view('<f4')

    rng = np.random.default_rng(args.seed)
    base = fvecs(args.base_fvecs, args.rows) if args.base_fvecs else rng.standard_normal((args.rows, args.dim), dtype=np.float32)
    probes = fvecs(args.query_fvecs, args.nq) if args.query_fvecs else rng.standard_normal((args.nq, args.dim), dtype=np.float32)
    if not np.isfinite(base).all() or not np.isfinite(probes).all():
        raise ValueError('Input contains non-finite values')
    # Noncontiguous IDs exercise the mapping from CAGRA row offsets to SQL IDs.
    sql_ids = np.arange(args.rows, dtype=np.int64) * 17 + 103
    valid_ids = set(map(int, sql_ids))
    # Ground truth is computed against this exact corpus, not the full SIFT1M set.
    truth = []
    base64 = base.astype(np.float64)
    norms = np.einsum('ij,ij->i', base64, base64)
    for start in range(0, args.nq, 16):
        q = probes[start:start+16].astype(np.float64)
        distances = norms[None, :] + np.einsum('ij,ij->i', q, q)[:, None] - 2 * q @ base64.T
        selected = np.argpartition(distances, 99, axis=1)[:, :100]
        ordered = np.take_along_axis(selected, np.argsort(np.take_along_axis(distances, selected, axis=1), axis=1), axis=1)
        truth.extend(sql_ids[ordered].tolist())
    del base64
    vector = lambda row: '[' + ','.join(format(float(v), '.9g') for v in row) + ']'
    encoded_probes = [vector(q) for q in probes]
    table = 'amd_bench_' + uuid.uuid4().hex[:12]
    connection = pymysql.connect(host=args.host, port=args.port, user=args.user,
        password=os.environ.get('SEEKDB_TEST_PASSWORD', ''), database=args.database,
        autocommit=True, connect_timeout=30, read_timeout=900, write_timeout=900)
    report = {'protocol_version': 1,
              'base_sha256': hashlib.sha256(memoryview(np.ascontiguousarray(base, dtype='<f4'))).hexdigest(),
              'query_sha256': hashlib.sha256(memoryview(np.ascontiguousarray(probes, dtype='<f4'))).hexdigest(),
              'id_mapping': 'row*17+103',
              'label': args.label, 'library': args.library, 'rows': args.rows,
              'dim': args.dim, 'nq': args.nq, 'seed': args.seed,
              'dataset': 'fvecs' if args.base_fvecs else 'synthetic',
              'scope': 'development SQL only; GPU path and resource gates require external profiling'}
    try:
        with connection.cursor() as cur:
            cur.execute(f'CREATE TABLE {table}(id BIGINT PRIMARY KEY, v VECTOR({args.dim}))')
            for start in range(0, args.rows, 256):
                cur.executemany(f'INSERT INTO {table}(id,v) VALUES (%s,%s)',
                    [(int(sql_ids[i]), vector(base[i])) for i in range(start, min(start+256, args.rows))])

            def search(q, k):
                cur.execute(f'SELECT id FROM {table} ORDER BY l2_distance(v,%s) APPROXIMATE LIMIT {k}', (q,))
                ids = [int(row[0]) for row in cur.fetchall()]
                if len(ids) != k or len(set(ids)) != k or not set(ids) <= valid_ids:
                    raise RuntimeError('result_integrity: missing, duplicate or invalid SQL IDs')
                return ids

            started = time.perf_counter()
            cur.execute(f'CREATE VECTOR INDEX idx_items ON {table}(v) WITH '
                f'(distance=l2,type=hnsw,lib={args.library},m=16,ef_construction=200,ef_search=64)')
            search(encoded_probes[0], 10)
            report['build_including_first_query_seconds'] = time.perf_counter() - started
            for k in (10, 100):
                elapsed = []
                recalled = 0
                for i, q in enumerate(encoded_probes):
                    started = time.perf_counter()
                    ids = search(q, k)
                    elapsed.append(time.perf_counter() - started)
                    recalled += len(set(ids) & set(truth[i][:k]))
                elapsed.sort()
                report[f'top{k}'] = {'qps': args.nq / sum(elapsed),
                    'p95_seconds': elapsed[math.ceil(.95 * len(elapsed)) - 1],
                    'recall': recalled / (args.nq * k), 'result_integrity': True}
            # Exercise smaller k again after larger k to catch stale search state.
            search(encoded_probes[0], 10)
    finally:
        with connection.cursor() as cur:
            cur.execute(f'DROP TABLE IF EXISTS {table}')
        connection.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
