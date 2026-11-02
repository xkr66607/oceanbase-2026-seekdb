"""Real GPU bridge benchmark. Does not claim to reproduce the hidden judge."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import resource
import time

import numpy as np


def prepare_sift(folder):
    import pyarrow.parquet as pq
    from threadpoolctl import threadpool_limits

    folder = Path(folder)
    arrays = []
    for split, count in (("train", 250000), ("test", 4096)):
        table = pq.read_table(folder / (split + ".parquet"))
        fields = [f.name for f in table.schema if "list" in str(f.type)]
        if len(fields) != 1:
            raise ValueError(str(table.schema))
        values = table[fields[0]].slice(0, count).combine_chunks()
        a = np.asarray(values.to_pylist(), dtype=np.float32)
        assert a.shape == (count, 128), a.shape
        arrays.append(a)
    base, query = arrays
    np.save(folder / "sift-base.npy", base)
    np.save(folder / "sift-query.npy", query)
    with threadpool_limits(limits=16):
        gt = ground_truth(base, query)
    np.save(folder / "sift-gt.npy", gt)


def ground_truth(base, query):
    """Float64 exact squared L2; recomputed on exactly this corpus."""
    b = np.asarray(base, dtype=np.float64)
    bn = np.einsum("ij,ij->i", b, b)
    result = np.empty((len(query), 100), np.uint32)
    for start in range(0, len(query), 64):
        q = np.asarray(query[start:start + 64], dtype=np.float64)
        distance = bn[None, :] + np.einsum("ij,ij->i", q, q)[:, None] - 2 * (q @ b.T)
        ids = np.argpartition(distance, 99, axis=1)[:, :100]
        order = np.argsort(np.take_along_axis(distance, ids, axis=1), axis=1, kind="stable")
        result[start:start + len(q)] = np.take_along_axis(ids, order, axis=1)
        if start % 512 == 0:
            print("ground_truth", start, len(query), flush=True)
    return result


def bind(path):
    lib = ct.CDLL(str(Path(path).resolve()))
    lib.seekdb_cuvs_build.argtypes = [ct.c_void_p, ct.c_long, ct.c_long]
    lib.seekdb_cuvs_build.restype = ct.c_void_p
    lib.seekdb_cuvs_search.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_long, ct.c_long, ct.c_void_p, ct.c_void_p]
    lib.seekdb_cuvs_search.restype = ct.c_int
    lib.seekdb_cuvs_free.argtypes = [ct.c_void_p]
    lib.seekdb_cuvs_free.restype = None
    lib.seekdb_cuvs_serialize.argtypes = [ct.c_void_p, ct.c_char_p]
    lib.seekdb_cuvs_serialize.restype = ct.c_int
    lib.seekdb_cuvs_deserialize.argtypes = [ct.c_char_p, ct.c_long, ct.c_long]
    lib.seekdb_cuvs_deserialize.restype = ct.c_void_p
    return lib


def recall(ids, truth):
    return float(np.mean([len(set(row.tolist()) & set(gt[:ids.shape[1]].tolist())) / ids.shape[1]
                          for row, gt in zip(ids, truth)]))


def validate(base, query, ids, distances):
    assert np.all(ids < len(base)), "out-of-range ID"
    assert np.isfinite(distances).all(), "nonfinite distance"
    assert (distances >= -1e-3).all(), "negative distance"
    assert np.all(np.diff(np.sort(ids, axis=1), axis=1) != 0), "duplicate ID"
    assert np.all(np.diff(distances, axis=1) >= -1e-3), "unsorted distance"
    selected = np.arange(0, len(query), max(1, len(query)//64))
    expected = np.sum((base[ids[selected]].astype(np.float64) - query[selected, None, :]) ** 2, axis=2)
    np.testing.assert_allclose(distances[selected], expected, rtol=2e-4, atol=0.1)


def benchmark(args):
    base = np.load(args.base)
    query = np.load(args.query)[:args.queries]
    truth = np.load(args.truth)[:args.queries]
    assert base.dtype == query.dtype == np.float32
    assert base.flags.c_contiguous and query.flags.c_contiguous
    assert base.shape[1] == query.shape[1]
    hip = ct.CDLL("libamdhip64.so")
    hip.hipDeviceSynchronize.restype = ct.c_int
    lib = bind(args.library)
    assert hip.hipDeviceSynchronize() == 0
    started = time.perf_counter()
    handle = lib.seekdb_cuvs_build(base.ctypes.data, *base.shape)
    assert handle, "build returned NULL"
    assert hip.hipDeviceSynchronize() == 0
    result = {"library": str(Path(args.library).resolve()), "base_shape": list(base.shape),
              "query_count": len(query), "build_seconds": time.perf_counter()-started,
              "queries_are_individual_calls": True, "repeats": args.repeats,
              "official_judge": False, "search": {}}
    print("BUILD", result["build_seconds"], flush=True)
    try:
        query_ptrs = [query.ctypes.data + i*base.shape[1]*4 for i in range(len(query))]
        for k in (10, 100):
            ids = np.empty((len(query), k), np.uint32)
            distance = np.empty((len(query), k), np.float32)
            calls = [(handle, ptr, 1, k, ids.ctypes.data+i*k*4, distance.ctypes.data+i*k*4)
                     for i, ptr in enumerate(query_ptrs)]
            for call in calls[:32]:
                assert lib.seekdb_cuvs_search(*call) == 0
            times = []
            latency_checks = []
            for repeat in range(args.repeats):
                latencies = []
                stalls = []
                started = time.perf_counter()
                for query_index, call in enumerate(calls):
                    before = time.perf_counter() if args.latencies else 0.0
                    code = lib.seekdb_cuvs_search(*call)
                    if code:
                        raise RuntimeError("search returned " + str(code))
                    if args.latencies:
                        elapsed = time.perf_counter() - before
                        latencies.append(elapsed)
                        if elapsed > .1:
                            stalls.append({"query": query_index, "seconds": elapsed})
                times.append(time.perf_counter()-started)
                if latencies:
                    latency_checks.append({"max_seconds": max(latencies),
                        "p99_seconds": float(np.quantile(latencies, .99)),
                        "over_100ms": len(stalls), "slow_queries": stalls[:10]})
                print("QUERY", k, repeat, times[-1], flush=True)
            validate(base, query, ids, distance)
            item = {"seconds": times, "median_qps": len(query)/float(np.median(times)),
                    "recall": recall(ids, truth)}
            if latency_checks:
                item["query_latency"] = latency_checks
            result["search"][str(k)] = item
            print("RESULT", k, json.dumps(item), flush=True)
        if args.snapshot:
            name = os.fsencode(args.snapshot)
            assert lib.seekdb_cuvs_serialize(handle, name) == 0
            lib.seekdb_cuvs_free(handle)
            handle = None
            handle = lib.seekdb_cuvs_deserialize(name, *base.shape)
            assert handle, "deserialize returned NULL"
            count = min(128, len(query))
            restored = np.empty((count, 100), np.uint32)
            restored_dist = np.empty((count, 100), np.float32)
            for i in range(count):
                assert lib.seekdb_cuvs_search(handle, query_ptrs[i], 1, 100,
                      restored.ctypes.data+i*400, restored_dist.ctypes.data+i*400) == 0
            validate(base, query[:count], restored, restored_dist)
            result["restored_recall100"] = recall(restored, truth[:count])
            result["snapshot_bytes"] = Path(args.snapshot).stat().st_size
    finally:
        if handle:
            lib.seekdb_cuvs_free(handle)
    result["max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    Path(args.output).write_text(json.dumps(result, indent=2))
    print("BENCHMARK_PASS", json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prepare-sift")
    p.add_argument("--library")
    p.add_argument("--base")
    p.add_argument("--query")
    p.add_argument("--truth")
    p.add_argument("--output")
    p.add_argument("--snapshot")
    p.add_argument("--queries", type=int, default=4096)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--latencies", action="store_true")
    a = p.parse_args()
    if a.prepare_sift:
        prepare_sift(a.prepare_sift)
    else:
        benchmark(a)
