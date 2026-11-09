"""Check the standalone CLI, with real process crashes and an in-memory oracle."""
import argparse
import contextlib
import math
from pathlib import Path
import queue
import random
import struct
import sys
import subprocess
import tempfile
import threading
import unittest

EXE: Path
ARTIFACTS: Path
TIMEOUT = 20


def command(directory: Path, *args: str) -> list[str]:
    return [str(EXE), "--data-dir", str(directory), *args]


def batch(directory: Path, *sql: str, mode: str = "exact") -> list[str]:
    result = subprocess.run(command(directory, "--mode", mode), input="\n".join(sql) + "\n",
                            encoding="utf-8", capture_output=True, timeout=TIMEOUT, check=False)
    if result.returncode != 0 or result.stderr:
        raise AssertionError(f"unexpected exit {result.returncode}: {result.stderr}")
    return result.stdout.splitlines()


@contextlib.contextmanager
def process(directory: Path):
    p = subprocess.Popen(command(directory), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, encoding="utf-8")
    stdout: queue.Queue[str | None] = queue.Queue()

    def read() -> None:
        for line in p.stdout:
            stdout.put(line.rstrip("\r\n"))
        stdout.put(None)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()

    def receive() -> str:
        line = stdout.get(timeout=TIMEOUT)
        if line is None:
            raise AssertionError(f"early EOF, exit={p.poll()}")
        return line

    def send(sql: str) -> str:
        p.stdin.write(sql + "\n")
        p.stdin.flush()
        return receive()

    try:
        if receive() != "READY":
            raise AssertionError("missing ready marker")
        yield p, send, receive
    finally:
        if p.poll() is None:
            p.kill()
            p.wait(timeout=TIMEOUT)
        reader.join(timeout=TIMEOUT)
        p.stdin.close()
        p.stdout.close()
        stderr = p.stderr.read()
        p.stderr.close()
        if stderr:
            raise AssertionError(f"unexpected stderr: {stderr}")


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


class MiniVectorDBTest(unittest.TestCase):
    def setUp(self) -> None:
        self.data = ARTIFACTS / self._testMethodName

    def test_multiline_unicode_and_reopen(self):
        self.assertEqual(batch(self.data,
            "CREATE TABLE docs (name VARCHAR(4),",
            " id BIGINT, embedding VECTOR(2), PRIMARY KEY (id));",
            "INSERT INTO docs (id,name,embedding) VALUES (2,'海🌊', '[0,1]'), (1,'x;''', [1,0]);",
            "SELECT * FROM docs ORDER BY name DESC;",
        ), ["READY", "OK\t0", "OK\t2", "RESULT\tname\tid\tembedding",
            "ROW\t海🌊\t2\t[0,1]", "ROW\tx;'\t1\t[1,0]", "END\t2"])
        self.assertEqual(batch(self.data, "SELECT id,name FROM docs WHERE id >= 1 AND id < 3 ORDER BY id;"),
                         ["READY", "RESULT\tid\tname", "ROW\t1\tx;'", "ROW\t2\t海🌊", "END\t2"])

    def test_multiline_statement_failure_preserves_earlier_transaction(self):
        self.assertEqual(batch(self.data,
            "CREATE TABLE t (id BIGINT PRIMARY KEY, v VARCHAR(2));",
            "BEGIN;",
            "INSERT INTO t VALUES (7,'ok');",
            "INSERT INTO t VALUES (1,'a'), (1,'b');",
            "INSERT INTO t VALUES (2,'a'), (3,'long');",
            "SELECT * FROM t;",
            "COMMIT;",
        ), ["READY", "OK\t0", "OK\t0", "OK\t1",
            "ERROR\tDUPLICATE_KEY\tduplicate primary key",
            "ERROR\tLENGTH\tVARCHAR character length exceeded",
            "RESULT\tid\tv", "ROW\t7\tok", "END\t1", "OK\t0"])
        self.assertEqual(batch(self.data, "SELECT * FROM t;"),
                         ["READY", "RESULT\tid\tv", "ROW\t7\tok", "END\t1"])

    def test_failed_statement_discards_flushed_log_chunks(self):
        data = "x" * 4096
        rows = ",".join(f"({i},'{data}')" for i in range(100))
        lines = batch(self.data,
            "CREATE TABLE t (id BIGINT PRIMARY KEY, body VARCHAR(4096));",
            "BEGIN;", "INSERT INTO t VALUES (200,'keep');",
            f"INSERT INTO t VALUES {rows},(200,'duplicate');",
            "SELECT id FROM t ORDER BY id;", "COMMIT;",
        )
        self.assertEqual(lines, ["READY", "OK\t0", "OK\t0", "OK\t1",
            "ERROR\tDUPLICATE_KEY\tduplicate primary key", "RESULT\tid", "ROW\t200", "END\t1", "OK\t0"])
        self.assertEqual(batch(self.data, "SELECT id FROM t ORDER BY id;"),
                         ["READY", "RESULT\tid", "ROW\t200", "END\t1"])

    def test_invalid_float32_and_unmodified_records(self):
        lines = batch(self.data, "CREATE TABLE t (id BIGINT PRIMARY KEY, e VECTOR(2));",
                      "INSERT INTO t VALUES (1,'[3.4028234663852886e38,-3.4028234663852886e38]');",
                      "INSERT INTO t VALUES (2,'[3.5e38,0]');",
                      "INSERT INTO t VALUES (3,'[NaN,0]');",
                      "INSERT INTO t VALUES (4,'[Infinity,0]');",
                      "INSERT INTO t VALUES (5,'[1]');",
                      "SELECT id,L2_DISTANCE(e,'[0,0]') AS d FROM t ORDER BY d LIMIT 1;")
        self.assertEqual(lines[:3], ["READY", "OK\t0", "OK\t1"])
        self.assertEqual([line.split("\t")[1] for line in lines[3:7]],
                         ["TYPE", "TYPE", "TYPE", "DIMENSION"])
        self.assertTrue(lines[-2].startswith("ROW\t1\t"))
        self.assertTrue(math.isfinite(float(lines[-2].split("\t")[2])))
        self.assertEqual(lines[-1], "END\t1")

    def test_filtered_topk_and_rollback(self):
        lines = batch(self.data,
            "CREATE TABLE docs (id BIGINT PRIMARY KEY, g VARCHAR(1), e VECTOR(2));",
            "INSERT INTO docs VALUES (3,'a',[3,0]), (2,'a',[-3,0]), (1,'b',[0,0]);",
            "CREATE VECTOR INDEX idx ON docs(e);",
            "SELECT id,L2_DISTANCE(e,[0,0]) AS d FROM docs WHERE g='a' ORDER BY d LIMIT 2;",
            "BEGIN;",
            "UPDATE docs SET e=[1,0] WHERE id=3;",
            "DELETE FROM docs WHERE id=2;",
            "SELECT id FROM docs WHERE g='a' ORDER BY L2_DISTANCE(e,[0,0]) LIMIT 10;",
            "ROLLBACK;",
            "SELECT id FROM docs WHERE g='a' ORDER BY L2_DISTANCE(e,[0,0]) LIMIT 10;",
            "SELECT id FROM docs ORDER BY g DESC LIMIT 0;",
        )
        self.assertEqual(lines, ["READY", "OK\t0", "OK\t3", "OK\t0",
            "RESULT\tid\td", "ROW\t2\t3", "ROW\t3\t3", "END\t2",
            "OK\t0", "OK\t1", "OK\t1", "RESULT\tid", "ROW\t3", "END\t1",
            "OK\t0", "RESULT\tid", "ROW\t2", "ROW\t3", "END\t2", "RESULT\tid", "END\t0"])
        self.assertEqual(batch(self.data, "CREATE VECTOR INDEX another ON docs(e);")[1].split("\t")[1],
                         "INDEX_EXISTS")

    def test_commit_ack_and_abandoned_transaction_survive_process_kills(self):
        with process(self.data) as (_, send, receive):
            self.assertEqual(send("CREATE TABLE t (id BIGINT PRIMARY KEY, v VARCHAR(8));"), "OK\t0")
            self.assertEqual(send("BEGIN;"), "OK\t0")
            self.assertEqual(send("INSERT INTO t VALUES (1,'durable');"), "OK\t1")
            self.assertEqual(send("COMMIT;"), "OK\t0")
        journal = self.data / "journal.mvd"
        confirmed = journal.stat().st_size
        with process(self.data) as (_, send, receive):
            self.assertEqual(send("SELECT * FROM t;"), "RESULT\tid\tv")
            self.assertEqual(receive(), "ROW\t1\tdurable")
            self.assertEqual(receive(), "END\t1")
            self.assertEqual(send("BEGIN;"), "OK\t0")
            self.assertEqual(send("UPDATE t SET v='lost' WHERE id=1;"), "OK\t1")
            self.assertEqual(send("INSERT INTO t VALUES (2,'gone');"), "OK\t1")
            self.assertEqual(send("SELECT * FROM t;"), "RESULT\tid\tv")
            self.assertEqual(receive(), "ROW\t1\tlost")
            self.assertEqual(receive(), "ROW\t2\tgone")
            self.assertEqual(receive(), "END\t2")
        self.assertGreater(journal.stat().st_size, confirmed)
        self.assertEqual(batch(self.data, "SELECT * FROM t;"),
                         ["READY", "RESULT\tid\tv", "ROW\t1\tdurable", "END\t1"])
        self.assertEqual(journal.stat().st_size, confirmed)
        self.assertEqual(batch(self.data, "SELECT * FROM t;")[-2], "ROW\t1\tdurable")

    def test_torn_commit_marker_keeps_all_or_none(self):
        batch(self.data, "CREATE TABLE t (id BIGINT PRIMARY KEY, v VARCHAR(8));")
        journal = self.data / "journal.mvd"
        previous = journal.stat().st_size
        batch(self.data, "BEGIN;", "INSERT INTO t VALUES (1,'one'),(2,'two');", "COMMIT;")
        complete = journal.read_bytes()
        self.assertGreater(len(complete), previous + 13)
        for label, n, expected in [
            ("torn-record", previous + 17, []),
            ("missing-marker", len(complete) - 13, []),
            ("torn-marker", len(complete) - 1, []),
            ("whole-marker", len(complete), ["ROW\t1\tone", "ROW\t2\ttwo"]),
        ]:
            with self.subTest(label=label):
                directory = self.data / label
                directory.mkdir()
                (directory / "journal.mvd").write_bytes(complete[:n])
                outcome = batch(directory, "SELECT * FROM t;")
                self.assertEqual(outcome[2:-1], expected)
                self.assertEqual(batch(directory, "SELECT * FROM t;"), outcome)

    def test_quit_rolls_back_ddl_and_rejects_unsupported(self):
        self.assertEqual(batch(self.data, "BEGIN;", "CREATE TABLE t (id BIGINT PRIMARY KEY);",
                               "INSERT INTO t VALUES (5);", ".quit"),
                         ["READY", "OK\t0", "OK\t0", "OK\t1"])
        lines = batch(self.data, "SELECT * FROM t;", "ALTER TABLE t ADD v BIGINT;")
        self.assertEqual([line.split("\t")[1] for line in lines[1:]], ["UNKNOWN_TABLE", "UNSUPPORTED"])

    def test_seeded_filtered_exact_against_independent_oracle(self):
        rng = random.Random(20261109)
        data = [(i, rng.randrange(3), [f32(rng.uniform(-2, 2)) for _ in range(4)]) for i in range(80)]
        rng.shuffle(data)
        insert = "INSERT INTO t VALUES " + ",".join(
            f"({i},{tag},[{','.join(map(str, vector))}])" for i, tag, vector in data
        ) + ";"
        sql = ["CREATE TABLE t (id BIGINT PRIMARY KEY, g BIGINT, e VECTOR(4));", insert]
        expected = []
        for k in (1, 3, 10, 100, 0):
            for tag in (0, 1, 2, 3):
                q = [f32(rng.uniform(-2, 2)) for _ in range(4)]
                sql.append(f"SELECT id,L2_DISTANCE(e,{q}) AS d FROM t WHERE g={tag} ORDER BY d LIMIT {k};")
                expected.append(sorted((math.dist(v, q), i) for i, g, v in data if g == tag)[:k])
        lines = iter(batch(self.data, *sql)[3:])
        for truth in expected:
            self.assertEqual(next(lines), "RESULT\tid\td")
            for distance, ident in truth:
                kind, got_id, got_distance = next(lines).split("\t")
                self.assertEqual((kind, int(got_id)), ("ROW", ident))
                self.assertAlmostEqual(float(got_distance), distance, places=11)
            self.assertEqual(next(lines), f"END\t{len(truth)}")
        self.assertIsNone(next(lines, None))

    def test_exact_index_matches_oracle_after_mutations(self):
        rng = random.Random(424242)
        rows = {i: (i % 3, [f32(rng.uniform(-4, 4)) for _ in range(6)]) for i in range(150)}
        questions = [([f32(rng.uniform(-4, 4)) for _ in range(6)], 7, rng.randrange(3))
                     for _ in range(3)]
        batch(self.data,
              "CREATE TABLE t (id BIGINT PRIMARY KEY, g BIGINT, e VECTOR(6));",
              "INSERT INTO t VALUES " + ",".join(
                  f"({i},{g},[{','.join(map(str, v))}])" for i, (g, v) in rows.items()) + ";",
              "CREATE VECTOR INDEX ix ON t(e);")

        def result_lines(statements):
            return [line for line in batch(self.data, *statements)
                    if line.startswith(("RESULT\t", "ROW\t", "END\t"))]

        def check(q, k, tag=None):
            if tag is None:
                sql = f"SELECT id,L2_DISTANCE(e,{q}) AS d FROM t ORDER BY d LIMIT {k};"
                truth = sorted((math.dist(v, q), i) for i, (_, v) in rows.items())[:k]
            else:
                sql = f"SELECT id,L2_DISTANCE(e,{q}) AS d FROM t WHERE g={tag} ORDER BY d LIMIT {k};"
                truth = sorted((math.dist(v, q), i) for i, (g, v) in rows.items() if g == tag)[:k]
            # The indexed path and the journal scan used inside a transaction
            # must both agree with the independent in-memory oracle.
            for lines in (result_lines([sql]), result_lines(["BEGIN;", sql, "ROLLBACK;"])):
                self.assertEqual(lines[0], "RESULT\tid\td")
                self.assertEqual(lines[-1], f"END\t{len(truth)}")
                for line, (distance, ident) in zip(lines[1:-1], truth):
                    kind, got_id, got_distance = line.split("\t")
                    self.assertEqual((kind, int(got_id)), ("ROW", ident))
                    self.assertAlmostEqual(float(got_distance), distance, places=11)

        for q, k, tag in questions:
            check(q, k, tag)
            check(q, k)
        nearest = questions[0][0]
        victim = next(i for i, (g, _) in rows.items() if g == questions[0][2] and i != 0)
        victim_tag = rows[victim][0]
        batch(self.data, f"UPDATE t SET e=[{','.join(map(str, nearest))}] WHERE id=0;")
        rows[0] = (rows[0][0], list(nearest))
        batch(self.data, f"DELETE FROM t WHERE id={victim};")
        del rows[victim]
        for q, k, tag in questions:
            check(q, k, tag)
            check(q, k)
        # Uncommitted changes must leave every committed answer untouched.
        batch(self.data, "BEGIN;", "UPDATE t SET e=[9,9,9,9,9,9] WHERE id=1;",
              "DELETE FROM t WHERE id=2;", "ROLLBACK;")
        for q, k, tag in questions:
            check(q, k, tag)
            check(q, k)
        # Re-inserting a deleted key must be visible to the rebuilt index.
        rows[victim] = (victim_tag, [f32(0.5)] * 6)
        batch(self.data,
              f"INSERT INTO t VALUES ({victim},{victim_tag},[0.5,0.5,0.5,0.5,0.5,0.5]);")
        for q, k, tag in questions:
            check(q, k, tag)

    def test_topk_distance_ties_follow_primary_key(self):
        setup = ["CREATE TABLE t (id BIGINT PRIMARY KEY, g BIGINT, e VECTOR(2));",
                 "INSERT INTO t VALUES (5,1,[1,0]),(4,1,[1,0]),(3,1,[1,0]),(2,1,[1,0]),"
                 "(1,1,[1,0]),(0,1,[1,0]),(9,1,[0,0]),(7,1,[0,0]),(8,2,[1,0]),(6,2,[0,1]);",
                 "CREATE VECTOR INDEX ix ON t(e);"]
        batch(self.data, *setup)

        def rows_of(statements):
            lines = batch(self.data, *statements)
            return [line[4:] for line in lines if line.startswith("ROW\t")]

        self.assertEqual(rows_of(["SELECT id FROM t WHERE g=1 ORDER BY L2_DISTANCE(e,[0,0]) LIMIT 4;"]),
                         ["7", "9", "0", "1"])
        self.assertEqual(rows_of(["SELECT id FROM t ORDER BY L2_DISTANCE(e,[0,0]) LIMIT 6;"]),
                         ["7", "9", "0", "1", "2", "3"])
        self.assertEqual(rows_of(["SELECT id FROM t WHERE g=1 ORDER BY L2_DISTANCE(e,[0,0]) LIMIT 10;"]),
                         ["7", "9", "0", "1", "2", "3", "4", "5"])
        # The journal scan path (inside a transaction) must break ties the same way.
        self.assertEqual(rows_of(["BEGIN;",
                                  "SELECT id FROM t ORDER BY L2_DISTANCE(e,[0,0]) LIMIT 6;",
                                  "ROLLBACK;"]),
                         ["7", "9", "0", "1", "2", "3"])


    def test_equal_distance_tie_returns_lowest_id(self):
        # Regression: both rows sit at exactly the same squared distance from the
        # zero vector (1 + 17.125 * 2**-56). A lane-wise AVX2 sum used to give the
        # two rows different last bits and the indexed path answered id=2, while
        # the journal scan answered id=1. Both statements must answer id=1.
        lines = batch(self.data,
            "CREATE TABLE t (id BIGINT PRIMARY KEY, e VECTOR(8));",
            "INSERT INTO t VALUES",
            " (1,[1,0,3.725290298461914e-09,0,0,3.725290298461914e-09,"
            "1.0244548320770264e-08,1.0244548320770264e-08]),",
            " (2,[1,0,0,0,3.725290298461914e-09,3.725290298461914e-09,"
            "1.0244548320770264e-08,1.0244548320770264e-08]);",
            "CREATE VECTOR INDEX ix ON t(e);",
            "SELECT id FROM t ORDER BY L2_DISTANCE(e,[0,0,0,0,0,0,0,0]) LIMIT 1;",
            "BEGIN;",
            "SELECT id FROM t ORDER BY L2_DISTANCE(e,[0,0,0,0,0,0,0,0]) LIMIT 1;",
            "ROLLBACK;",
            "SELECT id FROM t ORDER BY L2_DISTANCE(e,[0,0,0,0,0,0,0,0]) LIMIT 2;")
        self.assertEqual(lines, ["READY", "OK\t0", "OK\t2", "OK\t0",
            "RESULT\tid", "ROW\t1", "END\t1",
            "OK\t0",
            "RESULT\tid", "ROW\t1", "END\t1",
            "OK\t0",
            "RESULT\tid", "ROW\t1", "ROW\t2", "END\t2"])

    def test_equal_distance_ties_survive_limit_truncation(self):
        # The four rows hold the same multiset of squared terms in different
        # positions: the evaluator sees one distance for all of them, so every
        # LIMIT must return the primary keys in ascending order. A lane-wise sum
        # ranked row 0 farther (1 + 2 ulp instead of 1 + 1 ulp) and used to drop
        # it at the cutoff.
        t, u = 2.0 ** -28, 2.75 * 2.0 ** -28
        vectors = {
            0: [1.0, 0.0, t, 0.0, 0.0, t, u, u],
            1: [1.0, 0.0, 0.0, 0.0, t, t, u, u],
            2: [1.0, t, 0.0, t, 0.0, 0.0, u, u],
            3: [1.0, 0.0, t, 0.0, t, 0.0, u, u],
        }
        batch(self.data,
              "CREATE TABLE t (id BIGINT PRIMARY KEY, e VECTOR(8));",
              "INSERT INTO t VALUES " + ",".join(
                  f"({i},[{','.join(map(str, v))}])" for i, v in vectors.items()) + ";",
              "CREATE VECTOR INDEX ix ON t(e);")

        def ids(statements):
            return [line[4:] for line in batch(self.data, *statements)
                    if line.startswith("ROW\t")]

        query = "SELECT id FROM t ORDER BY L2_DISTANCE(e,[0,0,0,0,0,0,0,0]) LIMIT {};"
        for limit in (4, 3, 2, 1):
            expected = [str(i) for i in range(limit)]
            self.assertEqual(ids([query.format(limit)]), expected)
            self.assertEqual(ids(["BEGIN;", query.format(limit), "ROLLBACK;"]), expected)

    def test_sweep_partial_group_matches_evaluator(self):
        # Dimensions 12 and 20 run one/two full 8-wide vector groups plus a scalar
        # tail. Tail rows are permuted versions of the same base vector and some
        # rows are exact duplicates, so near-ties and true ties both occur across
        # the group/tail boundary. Every returned distance must match the
        # sequential evaluator bit for bit.
        rng = random.Random(20261110)
        tiny = [0.0, 2.0 ** -28, -(2.0 ** -28), 2.75 * 2 ** -27,
                -(2.75 * 2 ** -27), 2.0 ** -27]

        def evaluator(vector):
            squared = 0.0
            for x in vector:
                delta = x - 0.0
                squared += delta * delta
            return math.sqrt(squared)

        for dim in (12, 20):
            base = [1.0] + [f32(rng.choice(tiny)) for _ in range(dim - 1)]
            tail = list(range(8, dim))
            rows = {}
            for j in range(8):
                permuted = list(base)
                order = tail[:]
                rng.shuffle(order)
                for source, target in zip(tail, order):
                    permuted[target] = base[source]
                rows[j] = permuted
            for j in range(4):
                rows[8 + j] = list(rows[j])
            table = f"t{dim}"
            batch(self.data,
                  f"CREATE TABLE {table} (id BIGINT PRIMARY KEY, e VECTOR({dim}));",
                  f"INSERT INTO {table} VALUES " + ",".join(
                      f"({i},[{','.join(repr(x) for x in v)}])" for i, v in rows.items()) + ";",
                  f"CREATE VECTOR INDEX ix ON {table}(e);")
            query = "[" + ",".join("0" for _ in range(dim)) + "]"
            ordered = sorted((evaluator(v), i) for i, v in rows.items())
            for k in (0, 1, 3, 8, 11, 12, 20):
                statement = (f"SELECT id,L2_DISTANCE(e,{query}) AS d FROM {table} "
                             f"ORDER BY d LIMIT {k};")
                for lines in (batch(self.data, statement),
                              batch(self.data, "BEGIN;", statement, "ROLLBACK;")):
                    lines = [line for line in lines
                             if line.startswith(("RESULT\t", "ROW\t", "END\t"))]
                    truth = ordered[:k]
                    self.assertEqual(lines[0], "RESULT\tid\td")
                    self.assertEqual(lines[-1], f"END\t{len(truth)}")
                    self.assertEqual(len(lines) - 2, len(truth))
                    for line, (distance, ident) in zip(lines[1:-1], truth):
                        kind, got_id, got_distance = line.split("\t")
                        self.assertEqual((kind, int(got_id)), ("ROW", ident))
                        self.assertEqual(float(got_distance), distance)

    def test_near_tie_order_matches_evaluator_emulation(self):
        # Every vector starts with 1.0 and the remaining coordinates contribute
        # squares around 2**-56, so many distances are equal and the others differ
        # by one or two double ulps. Indexed selection and the SQL evaluator must
        # agree exactly, including tie order and the LIMIT cutoff.
        rng = random.Random(20261109)
        tiny = [0.0, 2.0 ** -28, -(2.0 ** -28), 2.75 * 2 ** -27,
                -(2.75 * 2 ** -27), 2.0 ** -27]
        rows = {i: (i % 4, [1.0] + [f32(rng.choice(tiny)) for _ in range(7)])
                for i in range(48)}
        batch(self.data,
              "CREATE TABLE t (id BIGINT PRIMARY KEY, g BIGINT, e VECTOR(8));",
              "INSERT INTO t VALUES " + ",".join(
                  f"({i},{g},[{','.join(repr(x) for x in v)}])"
                  for i, (g, v) in rows.items()) + ";",
              "CREATE VECTOR INDEX ix ON t(e);")

        def evaluator(vector):
            squared = 0.0
            for x in vector:
                delta = x - 0.0
                squared += delta * delta
            return math.sqrt(squared)

        query = "[0,0,0,0,0,0,0,0]"
        ordered = sorted((evaluator(v), i) for i, (_, v) in rows.items())
        cases = [(k, None) for k in (0, 1, 2, 5, 11, 23, 47, 48, 60)]
        cases += [(7, 2), (48, 3)]
        for k, tag in cases:
            if tag is None:
                truth = ordered[:k]
                statement = f"SELECT id,L2_DISTANCE(e,{query}) AS d FROM t ORDER BY d LIMIT {k};"
            else:
                truth = [entry for entry in ordered if rows[entry[1]][0] == tag][:k]
                statement = (f"SELECT id,L2_DISTANCE(e,{query}) AS d FROM t WHERE g={tag} "
                             f"ORDER BY d LIMIT {k};")
            for lines in (batch(self.data, statement),
                          batch(self.data, "BEGIN;", statement, "ROLLBACK;")):
                lines = [line for line in lines if line.startswith(("RESULT\t", "ROW\t", "END\t"))]
                self.assertEqual(lines[0], "RESULT\tid\td")
                self.assertEqual(lines[-1], f"END\t{len(truth)}")
                self.assertEqual(len(lines) - 2, len(truth))
                for line, (distance, ident) in zip(lines[1:-1], truth):
                    kind, got_id, got_distance = line.split("\t")
                    self.assertEqual((kind, int(got_id)), ("ROW", ident))
                    # Shortest round-trip formatting: this compares the bits.
                    self.assertEqual(float(got_distance), distance)

    def test_indexed_approximate_matches_exact_after_changes(self):
        setup = ["CREATE TABLE docs (id BIGINT PRIMARY KEY, g BIGINT, e VECTOR(2));"]
        values = ",".join(f"({i},{i % 4},[{i},0])" for i in range(256))
        setup += [f"INSERT INTO docs VALUES {values};", "CREATE VECTOR INDEX ix ON docs(e);"]
        self.assertEqual(batch(self.data, *setup)[-1], "OK\t0")
        query = "SELECT id FROM docs WHERE g=1 ORDER BY L2_DISTANCE(e,[129,0]) LIMIT 3;"
        rows = lambda lines: [line for line in lines if line.startswith("ROW\t")]
        self.assertEqual(rows(batch(self.data, query, mode="ann")), ["ROW\t129", "ROW\t125", "ROW\t133"])
        changes = batch(self.data, query, "UPDATE docs SET e=[129,0] WHERE id=1;", query,
                        "BEGIN;", "DELETE FROM docs WHERE id=1;", query, "ROLLBACK;", query,
                        "DELETE FROM docs WHERE id=129;", query, mode="ann")
        self.assertEqual(rows(changes), [
            "ROW\t129", "ROW\t125", "ROW\t133",
            "ROW\t1", "ROW\t129", "ROW\t125",
            "ROW\t129", "ROW\t125", "ROW\t133",
            "ROW\t1", "ROW\t129", "ROW\t125",
            "ROW\t1", "ROW\t125", "ROW\t133",
        ])
        self.assertEqual(rows(batch(self.data, query, mode="ann")), ["ROW\t1", "ROW\t125", "ROW\t133"])

    @unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux process memory limits")
    def test_disk_payload_larger_than_process_address_space_limit(self):
        import resource

        limit = 24 * 1024**2

        def restrict():
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

        with subprocess.Popen(command(self.data), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, encoding="utf-8", preexec_fn=restrict) as p:
            def send(sql):
                p.stdin.write(sql + "\n")
                p.stdin.flush()
                return p.stdout.readline().rstrip("\r\n")

            self.assertEqual(p.stdout.readline().strip(), "READY")
            self.assertEqual(send("CREATE TABLE t (id BIGINT PRIMARY KEY, body VARCHAR(4096));"), "OK\t0")
            padding = "x" * 4096
            for start in range(0, 6400, 100):
                values = ",".join(f"({i},'{padding}')" for i in range(start, start + 100))
                self.assertEqual(send("INSERT INTO t VALUES " + values + ";"), "OK\t100")
            self.assertEqual(send("SELECT id FROM t WHERE id >= 6398 ORDER BY id LIMIT 2;"), "RESULT\tid")
            self.assertEqual([p.stdout.readline().strip() for _ in range(3)], ["ROW\t6398", "ROW\t6399", "END\t2"])
            p.stdin.write(".quit\n")
            p.stdin.flush()
            p.wait(timeout=TIMEOUT)
            self.assertEqual((p.returncode, p.stderr.read()), (0, ""))
        self.assertGreater((self.data / "journal.mvd").stat().st_size, limit)
        out = subprocess.run(command(self.data), input="SELECT id FROM t WHERE id >= 6398 ORDER BY id LIMIT 2;\n",
                             encoding="utf-8", capture_output=True, preexec_fn=restrict, timeout=TIMEOUT, check=True)
        self.assertEqual(out.stdout.splitlines(), ["READY", "RESULT\tid", "ROW\t6398", "ROW\t6399", "END\t2"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True, type=Path)
    options = parser.parse_args()
    EXE = options.exe.resolve(strict=True)
    root = Path(__file__).resolve().parents[1]
    build = root / "build"
    build.mkdir(exist_ok=True)
    if build.resolve().parent != root:
        raise SystemExit("build must be inside the workspace")
    ARTIFACTS = Path(tempfile.mkdtemp(prefix="selftest-", dir=build))
    print(f"case data: {ARTIFACTS}", flush=True)
    unittest.main(argv=[__file__], verbosity=2)
