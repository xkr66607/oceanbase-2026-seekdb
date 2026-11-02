"""Compare actual SQL DDL + first query; never represents hidden judge results."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time

import numpy as np
import pymysql


def run(a):
    root = Path(a.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    library = Path(a.library).resolve()
    data = Path(a.data)
    base = np.load(data / (a.dataset + '-base.npy'))
    probes = np.load(data / (a.dataset + '-query.npy'))[:a.queries]
    truth = np.load(data / (a.dataset + '-gt.npy'))[:a.queries]
    ids = np.arange(len(base), dtype=np.int64) * 17 + 1000000000103
    valid = set(ids.tolist())
    def literal(row):
        return '[' + ','.join(format(float(x), '.9g') for x in row) + ']'
    encoded = [literal(q) for q in probes]
    pe = dict(os.environ, LD_LIBRARY_PATH=f'{library.parent}:/opt/hipvs/lib:/opt/rocm/lib')
    for key in ('OMP_NUM_THREADS', 'OMP_WAIT_POLICY', 'KMP_BLOCKTIME'):
        pe.pop(key, None)
    command = [a.observer, '--nodaemon', '--port', str(a.port),
        '--base-dir', str(root), '--data-dir', str(root/'store'), '--log-level', 'INFO',
        '--parameter', 'memory_budget=8G', '--parameter', 'datafile_size=8G',
        '--parameter', 'log_disk_size=2G', '--parameter', 'cpu_count=16',
        '--parameter', 'local_ip=127.0.0.1']
    process = None
    connection = None
    report = {'label': a.label, 'dataset': a.dataset, 'rows': len(base),
        'dimension': base.shape[1], 'queries': len(probes), 'library': str(library),
        'official_judge': False, 'search': {}}
    try:
        with (root/'console.log').open('a') as log:
            process = subprocess.Popen(command, cwd=root, env=pe, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError((root/'console.log').read_text(errors='replace')[-6000:])
            try:
                connection = pymysql.connect(host='127.0.0.1', port=a.port, user='root',
                    autocommit=True, connect_timeout=3, read_timeout=900, write_timeout=900)
                break
            except pymysql.MySQLError:
                time.sleep(1)
        assert connection is not None, 'server startup timed out'
        maps = Path(f'/proc/{process.pid}/maps').read_text()
        assert str(library) in maps, 'observer did not load the candidate library'
        report['loaded_candidate_library'] = True
        with connection.cursor() as cur:
            cur.execute('CREATE DATABASE IF NOT EXISTS amd_e2e')
            cur.execute('SET ob_query_timeout=900000000')
            cur.execute(f'CREATE TABLE amd_e2e.vectors(id BIGINT PRIMARY KEY,v VECTOR({base.shape[1]}))')
            ingestion = time.perf_counter()
            for first in range(0, len(base), 256):
                cur.executemany('INSERT INTO amd_e2e.vectors VALUES (%s,%s)',
                    [(int(ids[i]), literal(base[i])) for i in range(first, min(first+256, len(base)))])
                if first % 25088 == 0:
                    print('LOAD', a.label, a.dataset, first, flush=True)
            report['load_seconds_not_scored'] = time.perf_counter() - ingestion
            def query(q, k):
                cur.execute(f'SELECT id FROM amd_e2e.vectors ORDER BY l2_distance(v,%s) APPROXIMATE LIMIT {k}', (q,))
                out = [int(row[0]) for row in cur.fetchall()]
                assert len(out) == k and len(set(out)) == k and set(out) <= valid
                return out
            began = time.perf_counter()
            cur.execute('CREATE VECTOR INDEX idx_items ON amd_e2e.vectors(v) WITH '
                '(distance=l2,type=hnsw,lib=cuvs,m=16,ef_construction=200,ef_search=64)')
            report['ddl_seconds'] = time.perf_counter() - began
            query(encoded[0], 10)
            report['build_including_first_query_seconds'] = time.perf_counter() - began
            print('SQL_BUILD', json.dumps(report), flush=True)
            for k in (10, 100):
                recalled = 0
                elapsed = []
                for i, q in enumerate(encoded):
                    began = time.perf_counter()
                    found = query(q, k)
                    elapsed.append(time.perf_counter() - began)
                    recalled += len(set(found) & set(ids[truth[i, :k]].tolist()))
                report['search'][str(k)] = {'qps': len(probes)/sum(elapsed),
                    'recall': recalled/(len(probes)*k), 'max_seconds': max(elapsed),
                    'p99_seconds': float(np.quantile(elapsed, .99)),
                    'over_100ms': sum(x > .1 for x in elapsed)}
                print('SQL_QUERY', k, json.dumps(report['search'][str(k)]), flush=True)
            status = Path(f'/proc/{process.pid}/status').read_text()
            report['observer_peak_rss_kib'] = int(next(x.split()[1] for x in status.splitlines() if x.startswith('VmHWM:')))
        report['status'] = 'PASS'
        Path(a.output).write_text(json.dumps(report, indent=2) + '\n')
        print('SQL_END_TO_END_PASS', json.dumps(report), flush=True)
    finally:
        if connection:
            connection.close()
        if process and process.poll() is None:
            process.send_signal(signal.SIGTERM)
            process.wait(timeout=90)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('observer', 'library', 'root', 'data', 'dataset', 'output', 'label'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--queries', type=int, default=4096)
    p.add_argument('--port', type=int, default=3881)
    run(p.parse_args())
