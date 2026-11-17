"""Check the standalone CLI, with real process crashes and an in-memory oracle."""
import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import queue
import random
import struct
import sys
import subprocess
import tempfile
import threading
import unittest
import zlib

EXE: Path
ARTIFACTS: Path
TIMEOUT = 20


def command(directory: Path, *args: str) -> list[str]:
    return [str(EXE), "--data-dir", str(directory), "--protocol", "text", *args]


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

    def test_mixed_journal_vector_widths_survive_restart_and_crash(self):
        env = dict(os.environ)
        env.pop("MVD_DISABLE_JOURNAL_COMPACT", None)
        old_env = dict(env, MVD_DISABLE_JOURNAL_COMPACT="1")
        compact = [-0.0, 0.5] * 16
        raw = [0.5] * 31 + [0.1]
        with JsonSession(self.data, env=old_env) as db:
            self.assertTrue(db.execute("CREATE TABLE t (id BIGINT PRIMARY KEY,e VECTOR(32));")["ok"])
            self.assertTrue(db.execute(f"INSERT INTO t VALUES (1,{json.dumps(compact)});")["ok"])
            db.shutdown()

        with JsonSession(self.data, env=env) as db:
            self.assertTrue(db.execute("BEGIN;")["ok"])
            self.assertTrue(db.execute(f"INSERT INTO t VALUES (2,{json.dumps(compact)}),(3,{json.dumps(raw)});")["ok"])
            self.assertTrue(db.execute("COMMIT;")["ok"])
            # Also leave an uncommitted packed record before killing the process.
            self.assertTrue(db.execute("BEGIN;")["ok"])
            self.assertTrue(db.execute(f"UPDATE t SET e={json.dumps(compact)} WHERE id=3;")["ok"])

        with JsonSession(self.data, env=env) as db:
            got = db.execute("SELECT id,e FROM t ORDER BY id;")["rows"]
            self.assertEqual([r[0] for r in got], [1, 2, 3])
            for (_, result), expected in zip(got, (compact, compact, raw)):
                # The JSON reader may coerce -0 to int. Check its sign in the frame below.
                self.assertEqual(list(map(f32, result)), list(map(f32, expected)))
            query = json.dumps([0] * 32)
            other = json.dumps([1] * 32)
            rank = f"L2_DISTANCE(e,{query})"
            light = f"SELECT id,{rank} AS d FROM t ORDER BY d LIMIT 3;"
            projected = f"SELECT id,e,{rank} AS d,L2_DISTANCE(e,{other}) AS other FROM t ORDER BY d LIMIT 3;"
            before = [db.execute(sql)["rows"] for sql in (light, projected)]
            self.assertEqual([row[0] for row in before[0]], [1, 2, 3])
            self.assertEqual([[row[0], row[2]] for row in before[1]], before[0])
            self.assertTrue(db.execute("BEGIN;")["ok"])
            for sql, expected in zip((light, projected), before):
                self.assertEqual(db.execute(sql)["rows"], expected)
            self.assertTrue(db.execute("ROLLBACK;")["ok"])
            db.shutdown()

        journal = (self.data / "journal.mvd").read_bytes()
        offset = 0
        puts = []
        while offset < len(journal):
            magic, kind, size, checksum = struct.unpack_from("<4sBII", journal, offset)
            payload = journal[offset + 13:offset + 13 + size]
            self.assertEqual(magic, b"MVD1")
            self.assertEqual(len(payload), size)
            self.assertEqual(zlib.crc32(bytes([kind]) + payload), checksum)
            if kind in (2, 5):
                puts.append((kind, size, payload))
            offset += size + 13
        self.assertEqual([entry[0] for entry in puts], [2, 5, 2])
        self.assertEqual([entry[1] for entry in puts], [141, 77, 141])
        self.assertEqual(struct.unpack_from("<H", puts[1][2], 13)[0], 0x8000)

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

    def test_primary_key_lookup_sees_transaction_overlay(self):
        with JsonSession(self.data) as s:
            s.execute("CREATE TABLE t(id BIGINT PRIMARY KEY, tag VARCHAR(8), v VECTOR(2));")
            s.execute("INSERT INTO t VALUES (0,'old',[1,0]),(4,'other',[0,0]);")
            query = "SELECT tag,L2_DISTANCE(v,[0,0]) AS d FROM t WHERE id=0 ORDER BY d LIMIT 1;"
            self.assertEqual(s.execute(query)["rows"], [["old", 1]])
            s.execute("BEGIN;")
            self.assertEqual(s.execute("UPDATE t SET tag='new' WHERE id=0 AND id=4;")["affected_rows"], 0)
            self.assertEqual(s.execute("DELETE FROM t WHERE id=0 AND tag='old';")["affected_rows"], 1)
            self.assertEqual(s.execute(query)["rows"], [])
            s.execute("INSERT INTO t VALUES (0,'new',[3,4]);")
            self.assertEqual(s.execute(query)["rows"], [["new", 5]])
            s.execute("ROLLBACK;")
            self.assertEqual(s.execute(query)["rows"], [["old", 1]])
            s.shutdown()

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

    def test_index_vectors_roundtrip_mixed_values_and_mutations(self):
        # Indexed projection must preserve VECTOR values, including rows that
        # cannot use the optional lossless cache representation. Transactional
        # scans independently exercise the authoritative journal representation.
        for dimensions in (6, 12, 128):
            directory = self.data / str(dimensions)
            rows = {i: (i % 3, "row" + str(i),
                        [f32((i % 17 - 8) / 16 + d / 256)
                         for d in range(dimensions)]) for i in range(60)}
            rows[0] = (0, "edge", [f32(65504 if d % 2 else 2**-14)
                                   for d in range(dimensions)])
            rows[1] = (1, "fallback", [f32(0.1 if d % 2 else 1e-40)
                                       for d in range(dimensions)])
            query = "[" + ",".join(["0"] * dimensions) + "]"

            def verify(session):
                for where in ("", " WHERE g=1"):
                    sql = ("SELECT id,body,e,L2_DISTANCE(e," + query + ") AS d FROM t"
                           + where + " ORDER BY d LIMIT 100;")
                    response = session.execute(sql)
                    self.assertIs(response["ok"], True)
                    actual = response["rows"]
                    truth = sorted((math.sqrt(sum(float(x) * float(x) for x in v)), i)
                                   for i, (g, _, v) in rows.items() if not where or g == 1)
                    self.assertEqual([r[0] for r in actual], [i for _, i in truth])
                    # K exceeds the eligible population, so ANN must traverse
                    # every eligible row as well and preserve its projection.
                    self.assertEqual(session.execute(sql, mode="ann")["rows"], actual)
                    for row, (distance, ident) in zip(actual, truth):
                        self.assertEqual(row[1], rows[ident][1])
                        # JSON numbers use a shortest round-trip decimal, so
                        # compare reconstructed float32 bits, not Python doubles.
                        self.assertEqual([struct.pack('<f', x) for x in row[2]],
                                         [struct.pack('<f', x) for x in rows[ident][2]])
                        self.assertAlmostEqual(row[3], distance, places=9)
                    session.execute("BEGIN;")
                    self.assertEqual(session.execute(sql)["rows"], actual)
                    session.execute("ROLLBACK;")

            with JsonSession(directory) as session:
                session.execute("CREATE TABLE t(id BIGINT PRIMARY KEY,g BIGINT,"
                                f"body VARCHAR(20),e VECTOR({dimensions}));")
                values = ",".join(f"({i},{g},'{body}',{json.dumps(v)})"
                                  for i, (g, body, v) in rows.items())
                self.assertIs(session.execute("INSERT INTO t VALUES " + values + ";")["ok"], True)
                session.execute("CREATE VECTOR INDEX ix ON t(e);")
                verify(session)
                replacement = [f32(0.1)] * dimensions
                session.execute("UPDATE t SET e=" + json.dumps(replacement) + " WHERE id=0;")
                rows[0] = (0, "edge", replacement)
                session.execute("DELETE FROM t WHERE id=1;")
                del rows[1]
                verify(session)
                session.execute("BEGIN;")
                session.execute("DELETE FROM t WHERE id=2;")
                session.execute("ROLLBACK;")
                verify(session)
                session.shutdown()
            with JsonSession(directory) as session:
                verify(session)
                session.shutdown()

    def test_cluster_bounds_keep_exact_order_for_filtered_queries(self):
        rng = random.Random(249303)
        centers = [[-1 if cluster & (1 << (d % 4)) else 1 for d in range(32)]
                   for cluster in range(16)]
        rows = []
        for i in range(1536):
            center = centers[i % len(centers)]
            vector = [f32(x + rng.randrange(-2, 3) / 1024) for x in center]
            group = 7 if i == 1201 else i % 4
            rows.append((i - 768, group, vector))
        rng.shuffle(rows)
        with JsonSession(self.data) as s:
            self.assertTrue(s.execute("CREATE TABLE t(id BIGINT PRIMARY KEY,g BIGINT,v VECTOR(32));")["ok"])
            for start in range(0, len(rows), 96):
                batch_values = ",".join(f"({pk},{group},{v})" for pk, group, v in rows[start:start + 96])
                self.assertTrue(s.execute(f"INSERT INTO t VALUES {batch_values};")["ok"])
            self.assertTrue(s.execute("CREATE VECTOR INDEX ix ON t(v);")["ok"])
            for q in (centers[0], centers[5], [0] * 32):
                for group in (None, 1, 7, 8):
                    where = "" if group is None else f"WHERE g={group} "
                    sql = f"SELECT id,L2_DISTANCE(v,{q}) AS d FROM t {where}ORDER BY d LIMIT 10;"
                    truth = sorted((math.dist(vector, q), pk) for pk, g, vector in rows
                                   if group is None or g == group)[:10]
                    actual = s.execute(sql)["rows"]
                    self.assertEqual([pk for pk, _ in actual], [pk for _, pk in truth])
                    for (_, got), (expected, _) in zip(actual, truth, strict=True):
                        self.assertAlmostEqual(got, expected, places=12)
            s.shutdown()

    def test_vector_snapshot_across_other_table_changes(self):
        zero = [0.0] * 129
        half_vector = [0.5] + zero[1:]
        float_vector = [f32(0.1)] + zero[1:]
        top = f"SELECT id,v FROM a WHERE g=1 ORDER BY L2_DISTANCE(v,{zero}) LIMIT 1;"
        with JsonSession(self.data) as s:
            for table in ("a", "b"):
                self.assertTrue(s.execute(f"CREATE TABLE {table}(id BIGINT PRIMARY KEY,g BIGINT,"
                                          f"v VECTOR({len(zero)}));")["ok"])
            for start in range(0, 1024, 64):
                values = ",".join(f"({i},1,{half_vector if i % 2 == 0 else float_vector})"
                                  for i in range(start, start + 64))
                self.assertTrue(s.execute(f"INSERT INTO a VALUES {values};")["ok"])
            self.assertTrue(s.execute("CREATE VECTOR INDEX ix ON a(v);")["ok"])
            self.assertEqual(s.execute(top)["rows"][0][0], 1)
            self.assertEqual(f32(s.execute(top)["rows"][0][1][0]), float_vector[0])

            s.execute("BEGIN;")
            self.assertTrue(s.execute(f"INSERT INTO b VALUES (1,1,{zero});")["ok"])
            self.assertEqual(s.execute(top)["rows"][0][0], 1)
            s.execute("ROLLBACK;")
            self.assertEqual(s.execute(top)["rows"][0][0], 1)

            self.assertTrue(s.execute(f"INSERT INTO b VALUES (2,1,{zero});")["ok"])
            self.assertEqual(s.execute(f"SELECT id FROM b ORDER BY L2_DISTANCE(v,{zero}) LIMIT 1;")["rows"], [[2]])
            self.assertEqual(s.execute(top)["rows"][0][0], 1)
            self.assertTrue(s.execute(f"UPDATE a SET v={zero} WHERE id=8;")["ok"])
            self.assertEqual(s.execute(top)["rows"], [[8, zero]])
            # Exiting the session kills the writer after the success response.
        with JsonSession(self.data) as s:
            self.assertEqual(s.execute(top)["rows"], [[8, zero]])

    def test_wide_snapshot_and_text_filter_after_rebuild(self):
        long_text = "中" * 342
        vector = [0.5] + [0] * 31
        zero = [0] * 32
        sql = f"SELECT * FROM t WHERE tag='中' ORDER BY L2_DISTANCE(v,{zero}) LIMIT 2;"
        wide_filter = f"SELECT id FROM t WHERE body='' ORDER BY L2_DISTANCE(v,{zero}) LIMIT 2;"
        rows = [[4, "中", "", vector], [7, "中", long_text, vector]]

        with JsonSession(self.data) as s:
            self.assertTrue(s.execute("CREATE TABLE t (id BIGINT PRIMARY KEY, tag VARCHAR(8),"
                                      "body VARCHAR(4096), v VECTOR(32));")["ok"])
            self.assertTrue(s.execute(f"INSERT INTO t VALUES (7,'中','{long_text}',{vector}),"
                                      f"(4,'中','',{vector}),(3,'😀','{long_text}',{zero});")["ok"])
            self.assertTrue(s.execute("CREATE VECTOR INDEX ix ON t(v);")["ok"])
            self.assertEqual(s.execute(sql)["rows"], rows)
            self.assertEqual(s.execute(sql, mode="ann")["rows"], rows)
            self.assertEqual(s.execute(wide_filter)["rows"], [[4]])

            self.assertTrue(s.execute(f"UPDATE t SET tag='中',body='changed',v={zero} WHERE id=3;")["ok"])
            rows = [[3, "中", "changed", zero], rows[0]]
            self.assertEqual(s.execute(sql)["rows"], rows)
            self.assertEqual(s.execute(wide_filter)["rows"], [[4]])
            s.shutdown()
        with JsonSession(self.data) as s:
            self.assertEqual(s.execute(sql)["rows"], rows)
            self.assertEqual(s.execute(wide_filter)["rows"], [[4]])

    def test_long_vector_literals_round_at_float32_boundaries(self):
        literals = ("1.000000059604644775", "1.000000059604644776",
                    "9300000000000000001e-19", "3.402823466385288598e38",
                    "0.0000000000000000001", "-1.000000059604644776")
        bits = [0x3f800000, 0x3f800001, 0x3f6e147b, 0x7f7fffff, 0x1fec1e4a, 0xbf800001]
        array = "[" + ",".join(literals) + "]"
        with JsonSession(self.data) as s:
            self.assertTrue(s.execute("CREATE TABLE t(id BIGINT PRIMARY KEY, v VECTOR(6));")["ok"])
            self.assertTrue(s.execute(f"INSERT INTO t VALUES (1,{array}),(2,'{array}');")["ok"])
            self.assertFalse(s.execute("INSERT INTO t VALUES (3,[3.4028236e38,0,0,0,0,0]);")["ok"])
            rows = s.execute("SELECT v FROM t ORDER BY id;")["rows"]
            self.assertEqual(len(rows), 2)
            for (vector,) in rows:
                self.assertEqual([struct.unpack("<I", struct.pack("<f", x))[0] for x in vector], bits)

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


    def test_large_index_filters_preserve_ties(self):
        last_id = 17013
        with JsonSession(self.data) as session:
            session.execute("CREATE TABLE t (id BIGINT PRIMARY KEY, g BIGINT, e VECTOR(2));")
            rows = ",".join(f"({i},{4 if i == last_id else i % 3},[{1 if i % 2 else -1},0])"
                            for i in range(last_id, -1, -1))
            session.execute("INSERT INTO t VALUES " + rows + ";")
            session.execute("CREATE VECTOR INDEX ix ON t(e);")
            session.shutdown()

        with JsonSession(self.data) as session:
            queries = {
                f"id={last_id}": [[last_id, 1]],
                "g=1": [[i, 1] for i in range(1, 31, 3)],
                "g=4": [[last_id, 1]],
                "g=5": [],
            }
            for condition, expected in queries.items():
                sql = ("SELECT id,L2_DISTANCE(e,[0,0]) AS d FROM t WHERE " + condition
                       + " ORDER BY d LIMIT 10;")
                self.assertEqual(session.execute(sql)["rows"], expected)
                session.execute("BEGIN;")
                self.assertEqual(session.execute(sql)["rows"], expected)
                session.execute("ROLLBACK;")
            session.shutdown()

    def test_exact_topk_survives_float_prefilter_range(self):
        # At both extremes the float32 squared distances collapse to one value.
        # More than two prefilter buffers of rows force an actual truncation.
        for table, near, far in (("large", "1e20", "1e30"), ("tiny", "1e-30", "1e-24")):
            with self.subTest(table=table), JsonSession(self.data) as session:
                session.execute(f"CREATE TABLE {table} (id BIGINT PRIMARY KEY, g BIGINT, e VECTOR(2));")
                rows = ",".join(f"({i},1,[{near if i == 200 else far},0])" for i in range(1, 201))
                session.execute(f"INSERT INTO {table} VALUES {rows};")
                session.execute(f"CREATE VECTOR INDEX ix ON {table}(e);")
                tail = " ORDER BY L2_DISTANCE(e,[0,0]) LIMIT 1;"
                prefix = f"SELECT id FROM {table}"
                self.assertEqual(session.execute(prefix + tail)["rows"], [[200]])
                self.assertEqual(session.execute(prefix + " WHERE g=1" + tail)["rows"], [[200]])
                self.assertEqual(session.execute(prefix + " WHERE g=2" + tail)["rows"], [])
                session.execute(f"UPDATE {table} SET g=2 WHERE id=200;")
                self.assertEqual(session.execute(prefix + " WHERE g=1" + tail)["rows"], [[1]])
                self.assertEqual(session.execute(prefix + " WHERE g=2" + tail)["rows"], [[200]])
                session.shutdown()

    def test_exact_topk_survives_packed_rounding(self):
        # Both coordinates round to the same integer code, but the stored
        # float32 values differ. More than two buffers force a cutoff.
        tail = "," + ",".join(["-0.5"] * 31) + "]"
        origin = "[0" + tail
        outside = "[2" + tail
        with JsonSession(self.data) as session:
            session.execute("CREATE TABLE docs (id BIGINT PRIMARY KEY, g BIGINT, e VECTOR(32));")
            values = ",".join(f"({i},1,[{'1' if i == 269 else '1.000001'}{tail})" for i in range(1, 270))
            session.execute("INSERT INTO docs VALUES " + values + ";")
            session.execute("CREATE VECTOR INDEX ix ON docs(e);")
            for condition in ("", " WHERE g=1"):
                prefix = "SELECT id FROM docs" + condition + " ORDER BY L2_DISTANCE(e,"
                self.assertEqual(session.execute(prefix + origin + ") LIMIT 1;")["rows"], [[269]])
                self.assertEqual(session.execute(prefix + outside + ") LIMIT 1;")["rows"], [[1]])
            session.shutdown()

    def test_max_primary_key_with_overflowed_prefilter_distance(self):
        with JsonSession(self.data) as session:
            session.execute("CREATE TABLE t(id BIGINT PRIMARY KEY,e VECTOR(2));")
            session.execute("INSERT INTO t VALUES(9223372036854775807,[1e20,0]),(1,[2e20,0]);")
            session.execute("CREATE VECTOR INDEX ix ON t(e);")
            for k in (1, 2):
                sql = f"SELECT id FROM t ORDER BY L2_DISTANCE(e,[0,0]) LIMIT {k};"
                indexed = session.execute(sql)["rows"]
                session.execute("BEGIN;")
                scanned = session.execute(sql)["rows"]
                session.execute("ROLLBACK;")
                self.assertEqual(indexed, [[9223372036854775807], [1]][:k])
                self.assertEqual(indexed, scanned)
            session.shutdown()

    def test_jsonl_escaped_keys_and_overflow_key_duplicates(self):
        with JsonSession(self.data) as session:
            session.execute("CREATE TABLE t(id BIGINT PRIMARY KEY);")
            session.execute("INSERT INTO t VALUES(7);")
            def send(line):
                session.process.stdin.write(line + "\n")
                session.process.stdin.flush()
                return json.loads(session.process.stdout.readline())
            result = send(r'{"id":20,"\u006f\u0070":"exec\u0075te","\u0073ql":"SELECT id FROM t;","search_m\u006fde":"ex\u0061ct"}')
            self.assertTrue(result["ok"])
            self.assertEqual(result["rows"], [[7]])
            for count in (8, 20):
                extras = ",".join(f'"x{i}":0' for i in range(count))
                result = send("{" + extras + ',"id":21,"op":"execute","sql":"SELECT id FROM t;","op":"shutdown"}')
                self.assertFalse(result["ok"])
                self.assertEqual(result["error"]["code"], "PROTOCOL")
                self.assertEqual(session.execute("SELECT id FROM t;")["rows"], [[7]])
            session.shutdown()

    def test_quantizer_far_outside_stored_range_matches_scan(self):
        with JsonSession(self.data) as session:
            session.execute("CREATE TABLE t(id BIGINT PRIMARY KEY,e VECTOR(32));")
            session.execute("INSERT INTO t VALUES(1,[" + ",".join(["1e-30"] * 32) + "]);")
            session.execute("CREATE VECTOR INDEX ix ON t(e);")
            for value in ("1e30", "-1e30"):
                q = "[" + ",".join([value] * 32) + "]"
                sql = f"SELECT id,L2_DISTANCE(e,{q}) AS d FROM t ORDER BY d LIMIT 1;"
                indexed = session.execute(sql)["rows"]
                session.execute("BEGIN;")
                scanned = session.execute(sql)["rows"]
                session.execute("ROLLBACK;")
                self.assertEqual(indexed, scanned)
                self.assertEqual(indexed[0][0], 1)
            session.shutdown()

    def test_recovery_and_snapshot_cross_window_large_records(self):
        bodies = [(str(i) + "x") * (n // 2) for i, n in enumerate((262100, 32, 262150, 18, 270000), 1)]
        expected = [[i, body] for i, body in enumerate(bodies, 1)]
        sql = "SELECT id,body FROM t ORDER BY L2_DISTANCE(e,[0,0]) LIMIT 5;"
        with JsonSession(self.data) as session:
            session.execute("CREATE TABLE t(id BIGINT PRIMARY KEY,body VARCHAR(300000),e VECTOR(2));")
            for i, body in expected:
                session.execute(f"INSERT INTO t VALUES({i},'{body}',[0,{i}]);")
            session.execute("CREATE VECTOR INDEX ix ON t(e);")
            self.assertEqual(session.execute(sql)["rows"], expected)
            session.shutdown()
        with JsonSession(self.data) as session:
            self.assertEqual(session.execute(sql)["rows"], expected)
            session.shutdown()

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

    def test_packed_128_ties_and_partial_filtered_groups(self):
        rng = random.Random(128041)
        query = [1.0 if d % 3 == 0 else -1.0 for d in range(128)]
        rows = {}
        for i in range(37):
            ident = i - 19 if i != 36 else (1 << 62) + 1
            vec = [rng.randrange(-4, 5) / 4 for _ in query]
            if i in (0, 36):
                vec = query.copy()
            rows[ident] = (i % 2, vec)

        def literal(v):
            return "[" + ",".join(map(str, v)) + "]"

        batch(self.data,
              "CREATE TABLE p (id BIGINT PRIMARY KEY, g BIGINT, e VECTOR(128));",
              "INSERT INTO p VALUES " + ",".join(
                  f"({k},{g},{literal(v)})" for k, (g, v) in reversed(rows.items())) + ";",
              "CREATE VECTOR INDEX ix ON p(e);")
        for group in (None, 0, 1, 9):
            where = "" if group is None else f" WHERE g={group}"
            oracle = sorted((math.sqrt(sum((x - y) ** 2 for x, y in zip(vec, query))), key)
                            for key, (g, vec) in rows.items()
                            if group is None or g == group)
            for k in (1, 10, 23):
                lines = batch(self.data, f"SELECT id,L2_DISTANCE(e,{literal(query)}) AS d "
                                         f"FROM p{where} ORDER BY d LIMIT {k};")
                got = []
                for line in lines:
                    if line.startswith("ROW\t"):
                        _, key, distance = line.split("\t")
                        got.append((float(distance), int(key)))
                self.assertEqual(got, oracle[:k])

    def test_packed_radius_rescan_keeps_max_primary_key(self):
        # These vectors have the same packed distance, with the largest ID
        # closest in the original float32 coordinates.
        max_id = 2**63 - 1
        rows = [(i, [f32(0.999 + i / 1e6)] + [1.0] * 127) for i in range(640)]
        rows.append((max_id, [f32(0.998)] + [1.0] * 127))
        zero = [0] * 128
        with JsonSession(self.data) as session:
            self.assertTrue(session.execute("CREATE TABLE t(id BIGINT PRIMARY KEY,g BIGINT,v VECTOR(128));")["ok"])
            for i in range(0, len(rows), 64):
                values = ",".join(f"({key},1,{v})" for key, v in rows[i:i + 64])
                self.assertTrue(session.execute(f"INSERT INTO t VALUES {values};")["ok"])
            sql = f"SELECT id,L2_DISTANCE(v,{zero}) AS d FROM t WHERE g>=0 ORDER BY d LIMIT 2;"
            want = sorted((math.dist(v, zero), key) for key, v in rows)[:2]
            self.assertEqual([key for _, key in want], [max_id, 0])
            got = session.execute(sql)["rows"]
            self.assertEqual([key for key, _ in got], [key for _, key in want])
            for (_, actual), (expected, _) in zip(got, want, strict=True):
                self.assertAlmostEqual(actual, expected, places=12)
            session.shutdown()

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

    def test_data_dir_environment_default_and_override(self):
        environment = ARTIFACTS / (self._testMethodName + "-env")
        overridden = ARTIFACTS / (self._testMethodName + "-dir")
        env = dict(os.environ, MVD_DATA_DIR=str(environment))
        create = subprocess.run([str(EXE), "--protocol", "text"],
                                input="CREATE TABLE t (id BIGINT PRIMARY KEY);\nINSERT INTO t VALUES (7);\n",
                                env=env, encoding="utf-8", capture_output=True, timeout=TIMEOUT, check=False)
        self.assertEqual((create.returncode, create.stderr), (0, ""), create.stderr)
        self.assertEqual(create.stdout.splitlines(), ["READY", "OK\t0", "OK\t1"])
        self.assertTrue((environment / "journal.mvd").is_file())
        again = subprocess.run([str(EXE), "--protocol", "text"], input="SELECT id FROM t;\n", env=env,
                              encoding="utf-8", capture_output=True, timeout=TIMEOUT, check=False)
        self.assertEqual((again.returncode, again.stderr), (0, ""), again.stderr)
        self.assertEqual(again.stdout.splitlines(), ["READY", "RESULT\tid", "ROW\t7", "END\t1"])
        # An explicit --data-dir wins over the environment default.
        other = subprocess.run(command(overridden), input="SELECT id FROM t;\n", env=env,
                              encoding="utf-8", capture_output=True, timeout=TIMEOUT, check=False)
        self.assertEqual((other.returncode, other.stderr), (0, ""), other.stderr)
        self.assertEqual(other.stdout.splitlines(), ["READY", "ERROR\tUNKNOWN_TABLE\tunknown table: t"])
        self.assertTrue((overridden / "journal.mvd").is_file())

    @unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux process memory limits")
    def test_order_by_without_limit_under_memory_limit(self):
        import resource

        limit = 24 * 1024**2

        def restrict():
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

        def body(i):
            # Reverse-encoded numeric prefix: ordering by body is the reverse of
            # the id blocks, and 40 duplicate sort keys share one prefix.
            prefix = f"{9999 - i % 40:04d}"
            return prefix + "-" + "z" * (1024 - len(prefix) - 1)

        records = [(i, body(i)) for i in range(6400)]
        ascending = sorted(records, key=lambda r: (r[1], r[0]))
        descending = []
        for key in sorted({r[1] for r in records}, reverse=True):
            descending.extend([r for r in ascending if r[1] == key])

        def insert(send, start, count):
            values = ",".join(f"({i},'{body(i)}')" for i in range(start, start + count))
            self.assertEqual(send("INSERT INTO t VALUES " + values + ";"), f"OK\t{count}")

        def read_rows(p, header, expected_count):
            rows = []
            while True:
                line = p.stdout.readline().rstrip("\r\n")
                if line.startswith("END\t"):
                    self.assertEqual(int(line[4:]), expected_count)
                    self.assertEqual(len(rows), expected_count)
                    return rows
                self.assertTrue(line.startswith("ROW\t"), line[:64])
                fields = line[4:].split("\t")
                rows.append((int(fields[0]), fields[1]))

        with subprocess.Popen(command(self.data), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, encoding="utf-8", preexec_fn=restrict) as p:
            def send(sql):
                p.stdin.write(sql + "\n")
                p.stdin.flush()
                return p.stdout.readline().rstrip("\r\n")

            self.assertEqual(p.stdout.readline().strip(), "READY")
            self.assertEqual(send("CREATE TABLE t (id BIGINT PRIMARY KEY, body VARCHAR(1024));"), "OK\t0")
            for start in range(0, 6400, 100):
                insert(send, start, 100)
            self.assertEqual(send("SELECT id,body FROM t ORDER BY body;"), "RESULT\tid\tbody")
            self.assertEqual(read_rows(p, None, 6400), ascending)
            self.assertEqual(send("SELECT id,body FROM t ORDER BY body DESC;"), "RESULT\tid\tbody")
            self.assertEqual(read_rows(p, None, 6400), descending)
            self.assertEqual(send("SELECT id,body FROM t WHERE id <= 400 ORDER BY body;"), "RESULT\tid\tbody")
            self.assertEqual(read_rows(p, None, 401), [r for r in ascending if r[0] <= 400])
            # Uncommitted rows are visible to the transaction's own sort.
            self.assertEqual(send("BEGIN;"), "OK\t0")
            insert(send, 6400, 50)
            expected_txn = sorted(records + [(i, body(i)) for i in range(6400, 6450)],
                                  key=lambda r: (r[1], r[0]))
            self.assertEqual(send("SELECT id,body FROM t WHERE id >= 6390 ORDER BY body;"), "RESULT\tid\tbody")
            self.assertEqual(read_rows(p, None, 60), [r for r in expected_txn if r[0] >= 6390])
            self.assertEqual(send("ROLLBACK;"), "OK\t0")
            self.assertEqual(send("SELECT id,body FROM t WHERE id >= 6390 ORDER BY body;"), "RESULT\tid\tbody")
            self.assertEqual(read_rows(p, None, 10), [r for r in ascending if r[0] >= 6390])
            p.stdin.write(".quit\n")
            p.stdin.flush()
            p.wait(timeout=TIMEOUT)
            self.assertEqual((p.returncode, p.stderr.read()), (0, ""))
        self.assertFalse(any(self.data.glob(".sort-tmp/*")))
        restarted = subprocess.run(command(self.data), input="SELECT id FROM t WHERE id >= 6398 ORDER BY id DESC;\n",
                                   encoding="utf-8", capture_output=True, preexec_fn=restrict, timeout=TIMEOUT, check=True)
        self.assertEqual(restarted.stdout.splitlines(),
                         ["READY", "RESULT\tid", "ROW\t6399", "ROW\t6398", "END\t2"])

    @unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux file-size limits")
    def test_order_by_spill_write_failure_keeps_response_boundary(self):
        import hashlib
        import resource
        import signal

        limit = 1280 * 1024

        def restrict():
            resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))
            signal.signal(signal.SIGXFSZ, signal.SIG_IGN)

        def body(i):
            prefix = f"{9999 - i % 40:04d}"
            return prefix + "-" + "z" * (1024 - len(prefix) - 1)

        def digest():
            hasher = hashlib.sha256()
            with open(self.data / "journal.mvd", "rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    hasher.update(chunk)
            return hasher.hexdigest()

        inserts = []
        for start in range(1, 4001, 100):
            values = ",".join(f"({i},'{body(i)}')" for i in range(start, start + 100))
            inserts.append("INSERT INTO t VALUES " + values + ";")
        self.assertEqual(batch(self.data, "CREATE TABLE t (id BIGINT PRIMARY KEY, body VARCHAR(1024));", *inserts),
                         ["READY", "OK\t0"] + ["OK\t100"] * 40)
        journal_before = digest()

        with subprocess.Popen(command(self.data), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, encoding="utf-8", preexec_fn=restrict) as p:
            def send(sql):
                p.stdin.write(sql + "\n")
                p.stdin.flush()
                return p.stdout.readline().rstrip("\r\n")

            self.assertEqual(p.stdout.readline().strip(), "READY")
            # 10 spill segments (~924 KiB each) fit below the file size limit, so
            # the failure must happen while merging them; the reply has to be a
            # single ERROR, without a RESULT or ROW before it and without END.
            failed = send("SELECT * FROM t ORDER BY body;")
            self.assertTrue(failed.startswith("ERROR\tIO\t"), failed)
            self.assertIn("sort", failed)
            self.assertEqual(send("SELECT id FROM t ORDER BY id LIMIT 1;"), "RESULT\tid")
            self.assertEqual([p.stdout.readline().rstrip("\r\n") for _ in range(2)], ["ROW\t1", "END\t1"])
            p.stdin.write(".quit\n")
            p.stdin.flush()
            p.wait(timeout=TIMEOUT)
            self.assertEqual((p.returncode, p.stderr.read()), (0, ""))
        self.assertFalse(any(self.data.glob(".sort-tmp/*")))
        self.assertFalse((self.data / ".sort-tmp").exists())
        self.assertEqual(digest(), journal_before)


    def test_jsonl_handshake_types_and_error_continuation(self):
        special = "中文;'分号\t\n\\尾"
        literal = special.replace("\\", "\\\\").replace("'", "''")
        with JsonSession(self.data) as session:
            created = session.execute(
                "CREATE TABLE docs (id BIGINT PRIMARY KEY, content VARCHAR(32), embedding VECTOR(2));")
            self.assertEqual(created, {"id": 1, "ok": True})
            inserted = session.execute(
                "INSERT INTO docs VALUES (1,'" + literal + "','[3,4]'), "
                "(9007199254740993,'big','[0,1]');")
            self.assertEqual(inserted, {"id": 2, "ok": True, "affected_rows": 2})
            # A bare INSERT carries the statement text literally, including the
            # semicolon inside the string; nothing splits the JSON line on ';'.
            queried = session.execute("SELECT id, content, embedding FROM docs ORDER BY id;")
            self.assertEqual(queried["columns"], ["id", "content", "embedding"])
            self.assertEqual(queried["rows"], [[1, special, [3, 4]], [9007199254740993, "big", [0, 1]]])
            self.assertIsInstance(queried["rows"][1][0], int)
            self.assertEqual(queried["rows"][1][0], 9007199254740993)
            # Empty result sets keep the column names.
            empty = session.execute("SELECT id FROM docs WHERE id = 7;")
            self.assertEqual(empty, {"id": 4, "ok": True, "columns": ["id"], "rows": []})
            # SQL errors answer with a non-empty code and the session continues.
            failed = session.execute("SELECT missing FROM docs;")
            self.assertIs(failed["ok"], False)
            self.assertIsInstance(failed["error"]["code"], str)
            self.assertTrue(failed["error"]["code"])
            recovered = session.execute("SELECT id FROM docs ORDER BY id LIMIT 1;")
            self.assertEqual(recovered["rows"], [[1]])
            # id keeps its JSON type: string, large integer, and float.
            self.assertEqual(session.execute("SELECT id FROM docs LIMIT 1;", ident="client-7")["id"],
                             "client-7")
            big_id = session.execute("SELECT id FROM docs LIMIT 1;", ident=9007199254740993)["id"]
            self.assertIsInstance(big_id, int)
            self.assertEqual(big_id, 9007199254740993)
            self.assertEqual(session.execute("SELECT id FROM docs LIMIT 1;", ident=1.5)["id"], 1.5)
            session.shutdown()
        with JsonSession(self.data) as session:
            persisted = session.execute("SELECT id, content FROM docs ORDER BY id;")
            self.assertEqual(persisted["rows"], [[1, special], [9007199254740993, "big"]])
            session.shutdown()

    def test_jsonl_long_string_preserves_escapes_and_rejects_controls(self):
        with JsonSession(self.data) as session:
            session.execute("CREATE TABLE docs (id BIGINT PRIMARY KEY, v VARCHAR(256));")
            value = "x" * 81 + '"\\\t' + "尾"
            literal = value.replace("\\", "\\\\")
            self.assertTrue(session.execute(f"INSERT INTO docs VALUES (1,'{literal}');")["ok"])
            invalid = '{"id":90,"op":"execute","sql":"' + "x" * 80 + chr(1) + '"}\n'
            session.process.stdin.write(invalid)
            session.process.stdin.flush()
            error = json.loads(session.process.stdout.readline())
            self.assertIs(error["ok"], False)
            self.assertEqual(error["error"]["code"], "PROTOCOL")
            self.assertEqual(session.execute("SELECT v FROM docs WHERE id=1;")["rows"], [[value]])
            session.shutdown()

    def test_jsonl_mode_switch_and_transaction_continuity(self):
        with JsonSession(self.data) as session:
            session.execute("CREATE TABLE docs (id BIGINT PRIMARY KEY, embedding VECTOR(2));")
            session.execute("CREATE VECTOR INDEX docs_vec ON docs(embedding);")
            session.execute("INSERT INTO docs VALUES (1,'[0,0]'),(2,'[1,0]'),(3,'[0,2]');")
            exact = session.execute("SELECT id FROM docs ORDER BY L2_DISTANCE(embedding,'[0,0]') LIMIT 10;",
                                    mode="exact")
            approx = session.execute("SELECT id FROM docs ORDER BY L2_DISTANCE(embedding,'[0,0]') LIMIT 10;",
                                     mode="ann")
            self.assertEqual(exact["rows"], [[1], [2], [3]])
            self.assertEqual(approx["rows"], [[1], [2], [3]])
            session.execute("BEGIN;")
            session.execute("INSERT INTO docs VALUES (4,'[5,0]');")
            inside = session.execute("SELECT id FROM docs ORDER BY id;", mode="ann")
            self.assertEqual(inside["rows"], [[1], [2], [3], [4]])
            session.execute("ROLLBACK;")
            self.assertEqual(session.execute("SELECT id FROM docs ORDER BY id;")["rows"],
                             [[1], [2], [3]])
            session.execute("BEGIN;")
            session.execute("INSERT INTO docs VALUES (5,'[9,0]');")
            session.execute("COMMIT;")
            session.shutdown()
        with JsonSession(self.data) as session:
            self.assertEqual(session.execute("SELECT id FROM docs ORDER BY id;", mode="ann")["rows"],
                             [[1], [2], [3], [5]])
            session.shutdown()

    def test_jsonl_shutdown_rolls_back_and_restart_reuses_volume(self):
        with JsonSession(self.data) as session:
            session.execute("CREATE TABLE docs (id BIGINT PRIMARY KEY, content VARCHAR(16));")
            session.execute("INSERT INTO docs VALUES (1,'one'),(2,'two'),(3,'three');")
            session.execute("BEGIN;")
            session.execute("DELETE FROM docs WHERE id >= 1;")
            self.assertEqual(session.execute("SELECT id FROM docs ORDER BY id;")["rows"], [])
            # shutdown while the transaction is still open: the next process on
            # the same data directory must see the rolled-back rows.
            session.shutdown()
        with JsonSession(self.data) as session:
            self.assertEqual(session.execute("SELECT id FROM docs ORDER BY id;")["rows"],
                             [[1], [2], [3]])
            session.shutdown()

    @unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux file-size limits")
    def test_jsonl_spill_write_failure_keeps_single_error(self):
        import hashlib
        import resource
        import signal

        def body(i: int) -> str:
            prefix = f"{9999 - i % 40:04d}"
            return prefix + "-" + "z" * (1024 - len(prefix) - 1)

        def digest() -> str:
            hasher = hashlib.sha256()
            with open(self.data / "journal.mvd", "rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    hasher.update(chunk)
            return hasher.hexdigest()

        with JsonSession(self.data) as session:
            session.execute("CREATE TABLE t (id BIGINT PRIMARY KEY, body VARCHAR(1024));")
            for start in range(1, 4001, 100):
                values = ",".join(f"({i},'{body(i)}')" for i in range(start, start + 100))
                response = session.execute("INSERT INTO t VALUES " + values + ";")
                self.assertEqual(response["affected_rows"], 100)
            session.shutdown()
        journal_before = digest()

        limit = 1280 * 1024

        def restrict():
            resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))
            signal.signal(signal.SIGXFSZ, signal.SIG_IGN)

        with JsonSession(self.data, preexec_fn=restrict) as session:
            # 10 spill segments of ~924 KiB fit under the 1280 KiB cap, so the
            # failure has to happen in the intermediate merge. The response must
            # be one error object, without columns/rows, and the next request
            # must still be served by the same process.
            failed = session.execute("SELECT * FROM t ORDER BY body;")
            self.assertIs(failed["ok"], False)
            self.assertNotIn("columns", failed)
            self.assertNotIn("rows", failed)
            self.assertIn("sort", failed["error"]["message"])
            self.assertTrue(failed["error"]["code"])
            following = session.execute("SELECT id FROM t ORDER BY id LIMIT 1;")
            self.assertEqual(following["rows"], [[1]])
            session.shutdown()
        self.assertFalse((self.data / ".sort-tmp").exists())
        self.assertEqual(digest(), journal_before)

    @unittest.skipUnless(sys.platform.startswith("linux"),
                         "requires truncating a sort segment held open by the final merge")
    def test_jsonl_final_merge_read_failure_aborts_session(self):
        import hashlib
        import select
        import time

        def body(i: int) -> str:
            prefix = f"{9999 - i % 40:04d}"
            return prefix + "-" + "z" * (1024 - len(prefix) - 1)

        def digest() -> str:
            hasher = hashlib.sha256()
            with open(self.data / "journal.mvd", "rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    hasher.update(chunk)
            return hasher.hexdigest()

        rows = [(i, body(i)) for i in range(1, 4001)]
        expected = sorted(rows, key=lambda row: (row[1], row[0]))
        with JsonSession(self.data) as session:
            session.execute("CREATE TABLE t (id BIGINT PRIMARY KEY, body VARCHAR(1024));")
            for start in range(0, 4000, 100):
                values = ",".join(f"({i},'{body(i)}')" for i in range(start + 1, start + 101))
                self.assertEqual(
                    session.execute("INSERT INTO t VALUES " + values + ";")["affected_rows"], 100)
            control = session.execute("SELECT * FROM t ORDER BY body;")
            self.assertIs(control["ok"], True)
            self.assertEqual(control["columns"], ["id", "body"])
            self.assertEqual(control["rows"], [[i, text] for i, text in expected])
            session.shutdown()
        journal_before = digest()

        process = subprocess.Popen(json_command(self.data), stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            self.assertEqual(process.stdout.readline(), b'{"type":"ready"}\n')
            request = {"id": 1, "op": "execute", "sql": "SELECT * FROM t ORDER BY body;"}
            process.stdin.write((json.dumps(request) + "\n").encode("utf-8"))
            process.stdin.flush()

            partial = bytearray()
            run_count = 0
            prefix_seen = False
            deadline = time.monotonic() + TIMEOUT
            while time.monotonic() < deadline and not prefix_seen:
                ready, _, _ = select.select([process.stdout], [], [], 0.2)
                if not ready:
                    if process.poll() is not None:
                        break
                    continue
                chunk = os.read(process.stdout.fileno(), 1 << 16)
                if not chunk:
                    break
                partial.extend(chunk)
                if b'"rows":[' in partial:
                    prefix_seen = True
                    # The success header is only sent after prepare(), so these
                    # segments are exactly the inputs of the final merge that is
                    # streaming rows right now. Truncate their tails while the
                    # merge is still reading them.
                    runs = sorted((self.data / ".sort-tmp").glob("*/run-*.tmp"))
                    run_count = len(runs)
                    self.assertGreaterEqual(run_count, 2)
                    for path in runs:
                        size = path.stat().st_size
                        self.assertGreater(size, 1)
                        os.truncate(path, size - 1)
            self.assertTrue(prefix_seen, f"success prefix not observed, exit={process.poll()}")
            self.assertGreaterEqual(run_count, 2)

            deadline = time.monotonic() + TIMEOUT
            while True:
                ready, _, _ = select.select([process.stdout], [], [], 0.2)
                if ready:
                    chunk = os.read(process.stdout.fileno(), 1 << 16)
                    if not chunk:
                        break
                    partial.extend(chunk)
                elif process.poll() is not None:
                    trailing = os.read(process.stdout.fileno(), 1 << 16)
                    if not trailing:
                        break
                    partial.extend(trailing)
                if time.monotonic() > deadline:
                    self.fail("fault query did not terminate")
            process.wait(timeout=TIMEOUT)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=TIMEOUT)

        stderr = process.stderr.read().decode("utf-8", "replace")
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("aborting session", stderr)
        self.assertIn("corrupt sort spill", stderr)
        tail = bytes(partial)
        self.assertIn(b'"ok":true', tail)
        self.assertNotIn(b"\n", tail)
        self.assertFalse(tail.rstrip().endswith(b"}]}"))
        with self.assertRaises(json.JSONDecodeError):
            json.loads(tail.decode("utf-8"))
        # stdin is still open, yet the session stopped: a following request can
        # never be served by this process.
        with self.assertRaises(OSError):
            process.stdin.write(b'{"id":2,"op":"execute","sql":"SELECT id FROM t;"}\n')
            process.stdin.flush()
        for stream in (process.stdin, process.stdout, process.stderr):
            try:
                stream.close()
            except OSError:
                pass
        self.assertFalse((self.data / ".sort-tmp").exists())
        self.assertEqual(digest(), journal_before)

        with JsonSession(self.data) as session:
            recovered = session.execute("SELECT * FROM t ORDER BY body;")
            self.assertIs(recovered["ok"], True)
            self.assertEqual(recovered["rows"], [[i, text] for i, text in expected])
            session.shutdown()

    @unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux process memory limits")
    def test_jsonl_large_result_streams_under_memory_limit(self):
        import resource

        limit = 24 * 1024**2

        def restrict():
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

        def body(i: int) -> str:
            prefix = f"{9999 - i % 40:04d}"
            return prefix + "-" + "z" * (1024 - len(prefix) - 1)

        rows = [(i, body(i)) for i in range(1, 4001)]
        expected = sorted(rows, key=lambda row: (row[1], row[0]))
        with JsonSession(self.data, preexec_fn=restrict) as session:
            session.execute("CREATE TABLE t (id BIGINT PRIMARY KEY, body VARCHAR(1024));")
            for start in range(0, 4000, 100):
                values = ",".join(f"({i},'{body(i)}')" for i in range(start + 1, start + 101))
                self.assertEqual(session.execute("INSERT INTO t VALUES " + values + ";")["affected_rows"], 100)
            response = session.execute("SELECT id, body FROM t ORDER BY body;")
            self.assertIs(response["ok"], True)
            self.assertEqual(response["columns"], ["id", "body"])
            self.assertEqual(len(response["rows"]), 4000)
            self.assertEqual(response["rows"][:3], [[row[0], row[1]] for row in expected[:3]])
            self.assertEqual(response["rows"][-3:], [[row[0], row[1]] for row in expected[-3:]])
            session.shutdown()
        self.assertFalse((self.data / ".sort-tmp").exists())


def json_command(directory: Path, *args: str) -> list[str]:
    return [str(EXE), "--data-dir", str(directory), *args]


class JsonSession:
    """Minimal JSONL client mirroring the official checker's request pattern."""

    def __init__(self, directory: Path, *args: str, preexec_fn=None, env=None):
        self.process = subprocess.Popen(
            json_command(directory, *args), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, encoding="utf-8", preexec_fn=preexec_fn, env=env)
        self.sequence = 0
        ready = self.process.stdout.readline().rstrip("\r\n")
        if ready != '{"type":"ready"}':
            raise AssertionError(f"unexpected ready line: {ready!r}")

    def raw(self, payload: dict) -> dict:
        self.process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise AssertionError(f"early EOF, exit={self.process.poll()}")
        try:
            response = json.loads(line)
        except json.JSONDecodeError as error:
            raise AssertionError(f"invalid JSON response: {line[:240]!r}") from error
        if not isinstance(response, dict):
            raise AssertionError("response must be an object")
        return response

    def execute(self, sql: str, mode: str = "exact", ident=None) -> dict:
        if ident is None:
            self.sequence += 1
            ident = self.sequence
        response = self.raw({"id": ident, "op": "execute", "sql": sql, "search_mode": mode})
        if type(response.get("id")) is not type(ident) or response["id"] != ident:
            raise AssertionError(f"id mismatch: {response.get('id')!r} != {ident!r}")
        if type(response.get("ok")) is not bool:
            raise AssertionError("ok must be a JSON boolean")
        return response

    def shutdown(self) -> dict:
        self.sequence += 1
        response = self.raw({"id": self.sequence, "op": "shutdown"})
        if response != {"id": self.sequence, "ok": True}:
            raise AssertionError(f"unexpected shutdown response: {response!r}")
        self.process.stdin.close()
        self.process.wait(timeout=TIMEOUT)
        extra = self.process.stdout.read()
        stderr = self.process.stderr.read()
        self.process.stdout.close()
        self.process.stderr.close()
        if extra or self.process.returncode != 0 or stderr:
            raise AssertionError(f"exit={self.process.returncode} extra={extra!r} stderr={stderr!r}")
        return response

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait(timeout=TIMEOUT)
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            if not stream.closed:
                stream.close()
        return False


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
