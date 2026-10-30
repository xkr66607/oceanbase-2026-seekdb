"""Additional native SQL regressions; run after run_file_sql_basic.py."""
import argparse
import pymysql


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=12882)
    p.add_argument('--unix-socket')
    p.add_argument('--data-dir', required=True)
    a = p.parse_args()
    d = a.data_dir
    con = pymysql.connect(host=a.host, port=a.port, unix_socket=a.unix_socket, user='root', database='test',
                          charset='utf8mb4', autocommit=True, read_timeout=120)
    passed = 0
    with con.cursor() as c:
        def check(sql, expected):
            nonlocal passed
            c.execute(sql)
            rows = c.fetchall()
            assert rows == expected, (sql, rows, expected)
            passed += 1

        def error(sql):
            nonlocal passed
            try:
                c.execute(sql)
            except pymysql.MySQLError:
                passed += 1
            else:
                raise AssertionError('query unexpectedly succeeded: ' + sql)

        c.execute('set session enable_file_sql=ON')
        csv = f"read_csv('{d}/basic.csv')"
        js = f"read_ndjson('{d}/basic.jsonl')"
        pq = f"read_parquet('{d}/simple.parquet')"
        check(f'select count(*), sum(c.id) from {csv} c inner join {js} j on c.id=j.id where j.active=true', ((2, 4),))
        check(f'select c.id,j.name from {csv} c left join {js} j on c.id+10=j.id order by c.id', ((1, None), (2, None), (3, None)))
        check(f'select count(*),sum(p.c1) from {pq} p inner join {csv} c on p.c1=c.id', ((3, 6),))
        check(f'select active,count(*) from {csv} group by active having sum(score)>100 order by active', ((1, 2),))
        check(f'select count(*) from {csv} a join {csv} b on a.id<>b.id', ((6,),))
        check(f'select name from {csv} where id>1 order by score desc limit 1', (('Chen',),))
        c.execute('set session enable_file_sql=OFF')
        error(f'select count(*) from {csv}')
        c.execute('set session enable_file_sql=ON')
        error("select * from read_csv('/etc/passwd')")
        error("select * from glob('/etc/*')")
        error(f"copy (select id from {csv}) to '{d}/export.csv' (format csv, header)")
        error(f"copy (select json_extract(note, '$') from {csv}) to '{d}/failed-export.csv' (format csv)")
        check(f"select count(*) from glob('{d}/failed-export.csv')", ((0,),))
        check(f"select count(*) from glob('{d}/.file-sql-*')", ((0,),))
        check('select 1+1', ((2,),))
        c.execute('explain select 1')
        assert c.fetchall(), 'ordinary EXPLAIN returned no plan'
        passed += 1
        c.execute('drop table if exists file_sql_copy_probe')
        c.execute('create table file_sql_copy_probe(id bigint, name varchar(64))')
        try:
            c.execute("insert into file_sql_copy_probe values(9,'hello'),(10,NULL)")
            c.execute(f"copy file_sql_copy_probe to '{d}/table-export.csv' (format csv, header)")
            check(f"select id,name from read_csv('{d}/table-export.csv') order by id", ((9, 'hello'), (10, None)))
        finally:
            c.execute('drop table file_sql_copy_probe')
    con.close()
    print(f'PASS: {passed} additional native SQL regressions (JOIN, aggregate, rescan, switch, path limits, COPY rollback)')


if __name__ == '__main__':
    main()
