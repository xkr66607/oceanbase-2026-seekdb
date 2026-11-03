"""Real seekdb SQL lifecycle check; creates only its own disposable database."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import numpy as np
import pymysql
from threadpoolctl import threadpool_limits
import bench_bridge


def run(args):
    root = Path(args.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    library = Path(args.library).resolve()
    pe = dict(os.environ, LD_LIBRARY_PATH=f"{library.parent}:/opt/hipvs/lib:/opt/rocm/lib")
    # The candidate must run without an OMP environment override.
    pe.pop("OMP_NUM_THREADS", None)
    command = [args.observer, "--nodaemon", "--port", str(args.port),
               "--base-dir", str(root), "--data-dir", str(root/"store"),
               "--log-level", "INFO", "--parameter", "memory_budget=8G",
               "--parameter", "datafile_size=8G", "--parameter", "log_disk_size=2G",
               "--parameter", "cpu_count=16", "--parameter", "local_ip=127.0.0.1"]
    process = None
    connection = None
    reports = []
    probes = {}

    def start():
        nonlocal process, connection
        output = (root/"console.log").open("a")
        process = subprocess.Popen(command, cwd=root, env=pe, stdout=output, stderr=subprocess.STDOUT)
        output.close()
        deadline = time.monotonic()+180
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError("seekdb exited: " + (root/"console.log").read_text(errors="replace")[-6000:])
            try:
                connection = pymysql.connect(host="127.0.0.1", port=args.port, user="root",
                    autocommit=True, connect_timeout=3, read_timeout=600, write_timeout=600)
                return
            except pymysql.MySQLError:
                time.sleep(1)
        raise TimeoutError("seekdb startup timed out")

    def stop():
        nonlocal connection
        if connection:
            connection.close()
            connection = None
        if process and process.poll() is None:
            process.send_signal(signal.SIGTERM)
            process.wait(timeout=90)

    def literal(row):
        return "[" + ",".join(format(float(x), ".9g") for x in row) + "]"

    def query(cur, table, encoded, k):
        cur.execute(f"SELECT id FROM amd_lifecycle.{table} ORDER BY l2_distance(v,%s) APPROXIMATE LIMIT {k}", (encoded,))
        ids = [int(row[0]) for row in cur.fetchall()]
        assert len(ids)==k and len(set(ids))==k, (table, k, ids)
        return ids

    try:
        start()
        with connection.cursor() as cur:
            cur.execute("CREATE DATABASE IF NOT EXISTS amd_lifecycle")
            cur.execute("SET ob_query_timeout=600000000")
            for dim in (128, 256):
                if dim==128:
                    base = np.load(args.data+"/sift-base.npy")[:10000]
                    queries = np.load(args.data+"/sift-query.npy")[:128]
                else:
                    rng = np.random.default_rng(583012)
                    projection = np.linalg.qr(rng.normal(size=(256,48)))[0].astype(np.float32)
                    base = np.ascontiguousarray(rng.normal(size=(10000,48)).astype(np.float32) @ projection.T)
                    queries = np.ascontiguousarray(rng.normal(size=(128,48)).astype(np.float32) @ projection.T)
                with threadpool_limits(limits=4, user_api="blas"):
                    truth = bench_bridge.ground_truth(base, queries)
                ids = np.arange(len(base), dtype=np.int64)*17+1000000000103
                valid_ids = set(ids.tolist())
                table = "vectors"+str(dim)
                cur.execute(f"DROP TABLE IF EXISTS amd_lifecycle.{table}")
                cur.execute(f"CREATE TABLE amd_lifecycle.{table}(id BIGINT PRIMARY KEY, v VECTOR({dim}))")
                for first in range(0, len(base), 256):
                    cur.executemany(f"INSERT INTO amd_lifecycle.{table}(id,v) VALUES (%s,%s)",
                        [(int(ids[i]), literal(base[i])) for i in range(first,min(first+256,len(base)))])
                started = time.perf_counter()
                cur.execute(f"CREATE VECTOR INDEX idx ON amd_lifecycle.{table}(v) WITH "
                    "(distance=l2,type=hnsw,lib=cuvs,m=16,ef_construction=200,ef_search=64)")
                query(cur, table, literal(queries[0]), 10)
                result = {"dimension":dim,"rows":len(base),"ddl_and_first_query_seconds":time.perf_counter()-started}
                for k in (10,100):
                    began = time.perf_counter()
                    output = [query(cur,table,literal(q),k) for q in queries]
                    elapsed = time.perf_counter()-began
                    correct = sum(len(set(found)&set(ids[gt[:k]].tolist())) for found,gt in zip(output,truth))
                    quality = correct/(len(queries)*k)
                    assert quality>=0.95, (dim,k,quality)
                    assert all(found in valid_ids for found in np.asarray(output).reshape(-1))
                    result[str(k)]={"recall":quality,"qps":len(queries)/elapsed}
                probes[dim] = (literal(base[0]), int(ids[0]))
                reports.append(result)
                print("SQL_CREATE_QUERY_PASS",json.dumps(result),flush=True)
            cur.execute("DROP TABLE IF EXISTS amd_lifecycle.cpu_vectors")
            cur.execute("CREATE TABLE amd_lifecycle.cpu_vectors(id BIGINT PRIMARY KEY,v VECTOR(128))")
            cur.execute("INSERT INTO amd_lifecycle.cpu_vectors SELECT * FROM amd_lifecycle.vectors128")
            cur.execute("CREATE VECTOR INDEX cpu_idx ON amd_lifecycle.cpu_vectors(v) WITH "
                        "(distance=l2,type=hnsw,lib=vsag,m=16,ef_construction=200,ef_search=64)")
            assert probes[128][1] in query(cur,"cpu_vectors",probes[128][0],10)
            print("CPU_VSAG_PASS",flush=True)
        stop()
        start()
        with connection.cursor() as cur:
            for dim,(encoded,expected) in probes.items():
                for k in (10,100,10):
                    assert expected in query(cur,"vectors"+str(dim),encoded,k)
            assert probes[128][1] in query(cur,"cpu_vectors",probes[128][0],10)
            print("SQL_RESTART_PASS",flush=True)
            encoded,old_id = probes[128]
            cur.execute("DELETE FROM amd_lifecycle.vectors128 WHERE id=%s",(old_id,))
            assert old_id not in query(cur,"vectors128",encoded,10)
            cur.execute("INSERT INTO amd_lifecycle.vectors128 VALUES (%s,%s)",(9000000000001,encoded))
            assert 9000000000001 in query(cur,"vectors128",encoded,10)
            print("SQL_DELETE_INSERT_PASS",flush=True)
    finally:
        stop()
    result={"status":"PASS","library":str(library),"observer":args.observer,"cases":reports,
            "restart":True,"cpu_vsag":True,"mutations":True,"official_judge":False}
    Path(args.output).write_text(json.dumps(result,indent=2))
    print("SQL_LIFECYCLE_PASS",json.dumps(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--observer",required=True)
    p.add_argument("--library",required=True)
    p.add_argument("--root",required=True)
    p.add_argument("--data",required=True)
    p.add_argument("--port",type=int,default=3881)
    p.add_argument("--output",required=True)
    run(p.parse_args())
