"""Run the unmodified competition SQL statements against a real seekdb server.

Fixture installation and server startup are separate so this runner does not
delete files or launch a different database engine. The data directory must
contain the four official fixtures and no export.csv before each run.
"""
import argparse
import datetime
import difflib
from pathlib import Path
import pymysql


def render(value):
    if value is None:
        return 'NULL'
    if isinstance(value, bytes):
        return value.decode('utf-8')
    if isinstance(value, float):
        return format(value, '.15g')
    if isinstance(value, (datetime.date, datetime.datetime)):
        return str(value)
    return str(value)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=12882)
    p.add_argument('--user', default='root')
    p.add_argument('--unix-socket')
    p.add_argument('--data-dir', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    root = Path(__file__).resolve().parents[4]
    suite = root / 'tools/deploy/mysql_test/test_suite/file_sql'
    con = pymysql.connect(host=a.host, port=a.port, user=a.user, unix_socket=a.unix_socket,
                          charset='utf8mb4', autocommit=True,
                          read_timeout=120, write_timeout=30)
    output = []
    results_enabled = True
    expected_error = None
    pending = []
    statements = 0
    with con.cursor() as cursor:
        cursor.execute('create database if not exists test')
        cursor.execute('use test')
        cursor.execute('set global secure_file_priv = %s', (a.data_dir,))
        for line_no, line in enumerate((suite / 't/file_sql_basic.test').read_text().splitlines(), 1):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if line.startswith('--'):
                if line.startswith('--echo '):
                    output.append(line[len('--echo '):])
                elif line == '--disable_result_log':
                    results_enabled = False
                elif line == '--enable_result_log':
                    results_enabled = True
                elif line.startswith('--error '):
                    expected_error = int(line.split()[1])
                continue
            if line.startswith('let '):
                continue
            pending.append(line)
            if not line.endswith(';'):
                continue
            sql = ' '.join(pending)
            pending.clear()
            if sql.startswith('eval '):
                sql = sql[5:]
            sql = sql.replace('$FILE_SQL_DATA_DIR', a.data_dir)
            try:
                cursor.execute(sql)
                if expected_error is not None:
                    raise AssertionError(f'line {line_no}: expected error {expected_error}, query succeeded: {sql}')
                if cursor.description:
                    rows = cursor.fetchall()
                    if results_enabled:
                        output.append('\t'.join(c[0] for c in cursor.description))
                        output.extend('\t'.join(render(v) for v in row) for row in rows)
            except pymysql.MySQLError as e:
                if expected_error != e.args[0]:
                    raise AssertionError(f'line {line_no}: {sql}: {e}') from e
            expected_error = None
            statements += 1
    con.close()
    actual = '\n'.join(output) + '\n'
    Path(a.output).write_text(actual, encoding='utf-8')
    expected = (suite / 'r/mysql/file_sql_basic.result').read_text()
    if actual != expected:
        diff = ''.join(difflib.unified_diff(expected.splitlines(True), actual.splitlines(True),
                                            fromfile='official expected', tofile='actual seekdb'))
        raise AssertionError(diff)
    print(f'PASS: {statements} official SQL statements; output exactly matches file_sql_basic.result')


if __name__ == '__main__':
    main()
