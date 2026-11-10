"""Synthetic local text-protocol workload matching the published shape, not the official driver."""
import argparse
import contextlib
import heapq
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import tempfile
import time


@contextlib.contextmanager
def database(exe, directory, mode):
    with subprocess.Popen([str(exe), "--data-dir", str(directory), "--protocol", "text", "--mode", mode],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          encoding="utf-8") as process:
        client = Client(process)
        if client.read() != "READY":
            raise AssertionError("expected READY")
        try:
            yield client
        finally:
            if process.poll() is None:
                try:
                    process.stdin.write(".quit\n")
                    process.stdin.flush()
                    process.wait(timeout=10)
                except (BrokenPipeError, subprocess.TimeoutExpired):
                    process.kill()
                    process.wait(timeout=10)
            err = process.stderr.read()
            if process.returncode != 0 or err:
                raise AssertionError(f"database exit={process.returncode}: {err}")


class Client:
    def __init__(self, process):
        self.process = process

    def read(self):
        line = self.process.stdout.readline()
        if not line:
            raise AssertionError("database closed stdout before reply")
        return line.rstrip("\r\n")

    def request(self, sql):
        self.process.stdin.write(sql + "\n")
        self.process.stdin.flush()
        return self.read()

    def ok(self, sql, count):
        reply = self.request(sql)
        if reply != f"OK\t{count}":
            raise AssertionError(reply)

    def select(self, sql, header):
        reply = self.request(sql)
        if reply != header:
            raise AssertionError(reply)
        rows = []
        while True:
            line = self.read()
            if line.startswith("END\t"):
                if int(line[4:]) != len(rows):
                    raise AssertionError("invalid result count")
                return rows
            if not line.startswith("ROW\t"):
                raise AssertionError(line)
            rows.append(line[4:].split("\t"))

    def resources(self):
        root = Path("/proc") / str(self.process.pid)
        if not root.is_dir():
            return None
        status = dict(line.split(":", 1) for line in (root / "status").read_text().splitlines() if ":" in line)
        io = dict(line.split(": ", 1) for line in (root / "io").read_text().splitlines())
        return {
            "process_peak_rss_kib": int(status["VmHWM"].split()[0]),
            "process_read_bytes": int(io["read_bytes"]),
            "process_write_bytes": int(io["write_bytes"]),
        }


def vector(rng, dimensions):
    return [rng.randrange(-256, 257) / 256 for _ in range(dimensions)]


def vector_text(values):
    return "[" + ",".join(map(str, values)) + "]"


def workload(rows, queries, dimensions, seed):
    rng = random.Random(seed)
    records = [(i, i % 8, vector(rng, dimensions)) for i in range(rows)]
    writes = []
    for start in range(0, rows, 100):
        chunk = records[start:start + 100]
        writes.append(("INSERT INTO docs VALUES " + ",".join(
            f"({i},{tag},{vector_text(v)})" for i, tag, v in chunk
        ) + ";", len(chunk)))
    questions = []
    for i in range(queries):
        q = vector(rng, dimensions)
        tag = rng.randrange(8) if i % 2 else None
        where = f" WHERE category={tag}" if tag is not None else ""
        sql = f"SELECT id,L2_DISTANCE(e,{vector_text(q)}) AS d FROM docs{where} ORDER BY d LIMIT 10;"
        truth = heapq.nsmallest(10, (
            (math.dist(v, q), pk) for pk, g, v in records if tag is None or g == tag
        ))
        questions.append((sql, q, tag, truth))
    return records, writes, questions


def run(exe, data, records, writes, questions, dimensions, mode):
    with database(exe, data, "exact") as db:
        db.ok(f"CREATE TABLE docs (id BIGINT PRIMARY KEY, category BIGINT, e VECTOR({dimensions}));", 0)
        start = time.perf_counter()
        for sql, count in writes:
            db.ok(sql, count)
        write_ms = (time.perf_counter() - start) * 1000
        write_resources = db.resources()

    # Check every persisted row after a fresh start, outside the timed workload.
    with database(exe, data, "exact") as db:
        restored = db.select("SELECT id,category,e FROM docs ORDER BY id;", "RESULT\tid\tcategory\te")
        if len(restored) != len(records):
            raise AssertionError("restart lost rows")
        for got, (i, tag, v) in zip(restored, records, strict=True):
            # Decimal vector output is rounded for float32 round-trip.
            if int(got[0]) != i or int(got[1]) != tag or json.loads(got[2]) != v:
                import struct
                def f32(x):
                    return struct.unpack("<f", struct.pack("<f", x))[0]
                if int(got[0]) != i or int(got[1]) != tag or list(map(f32, json.loads(got[2]))) != v:
                    raise AssertionError(f"restart row mismatch: {i}")
        db.ok("CREATE VECTOR INDEX ix ON docs(e);", 0)

    with database(exe, data, mode) as db:
        header = "RESULT\tid\td"
        for sql, *_ in questions[:min(10, len(questions))]:
            db.select(sql, header)
        start = time.perf_counter()
        results = [db.select(sql, header) for sql, *_ in questions]
        query_ms = (time.perf_counter() - start) * 1000
        query_resources = db.resources()

    recalls = {"filtered": [], "unfiltered": []}
    for received, (_, q, tag, truth) in zip(results, questions, strict=True):
        got = [(float(dist), int(pk)) for pk, dist in received]
        ids = [pk for _, pk in got]
        if len(got) != len(truth) or len(set(ids)) != len(got) or sorted(got) != got:
            raise AssertionError("wrong cardinality, duplicate IDs, or order")
        for distance, pk in got:
            if pk < 0 or pk >= len(records) or (tag is not None and records[pk][1] != tag):
                raise AssertionError("returned row does not satisfy the filter")
            if not math.isclose(distance, math.dist(records[pk][2], q), rel_tol=1e-12, abs_tol=1e-12):
                raise AssertionError("incorrect L2 distance")
        expected = {pk for _, pk in truth}
        if mode == "exact" and ids != [pk for _, pk in truth]:
            raise AssertionError("incorrect exact TopK")
        if truth:
            recalls["unfiltered" if tag is None else "filtered"].append(len(set(ids) & expected) / len(truth))
    averages = {group: statistics.mean(scores) for group, scores in recalls.items()}
    if min(averages.values()) < 0.95:
        raise AssertionError(f"recall gate failed: {averages}")
    return {
        "write_ms": round(write_ms, 3),
        "query_ms": round(query_ms, 3),
        "recall_at_10": averages,
        "write_process_counters": write_resources,
        "query_process_counters": query_resources,
        "journal_bytes": (data / "journal.mvd").stat().st_size,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--rows", type=int, default=10000)
    parser.add_argument("--queries", type=int, default=1000)
    parser.add_argument("--dimensions", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--mode", choices=["exact", "ann"], default="exact")
    options = parser.parse_args()
    if options.rows < 8 or options.queries < 2 or options.dimensions < 1 or options.rounds < 1:
        parser.error("minimum workload is 8 rows, 2 queries, 1 dimension, and 1 round")
    exe = options.exe.resolve(strict=True)
    root = Path(__file__).resolve().parents[1]
    build = root / "build"
    build.mkdir(exist_ok=True)
    if build.resolve().parent != root:
        raise SystemExit("build must be inside the workspace")
    artifacts = Path(tempfile.mkdtemp(prefix="perf-", dir=build))
    print(f"Artifacts: {artifacts} (local text protocol, not the official JSONL driver)", flush=True)
    records, writes, questions = workload(options.rows, options.queries, options.dimensions, options.seed)
    values = []
    for i in range(options.rounds):
        row = run(exe, artifacts / f"round-{i+1}", records, writes, questions, options.dimensions, options.mode)
        values.append(row)
        print(json.dumps({"round": i + 1, **row}), flush=True)
    result = {
        "executable_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
        "protocol": "text",
        "workload": {k: v for k, v in vars(options).items() if k != "exe"},
        "rounds": values,
        "median_write_ms": statistics.median(row["write_ms"] for row in values),
        "median_query_ms": statistics.median(row["query_ms"] for row in values),
        "scope": "synthetic fixture, local text protocol, process counters, not official cgroup metrics",
    }
    (artifacts / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"median_write_ms": result["median_write_ms"],
                      "median_query_ms": result["median_query_ms"]}), flush=True)


if __name__ == "__main__":
    main()
