#!/usr/bin/env python3
"""Run the contest mysqltests and extra SQL checks against a built seekdb."""
import argparse
import hashlib
import importlib.util
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace


def sql_string(value):
    return "'" + value.replace('\\', '\\\\').replace("'", "''") + "'"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--client-dir', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--port', type=int, default=12881)
    parser.add_argument('--cold-start-only', action='store_true')
    parser.add_argument('--require-async-overlap', action='store_true')
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    (args.work / 'result.json').write_text(json.dumps({'pass': False, 'checks': [], 'started': time.time()}))
    client = args.client_dir / 'bin/obclient'
    mysqltest = args.client_dir / 'bin/mysqltest'
    os.environ['LD_LIBRARY_PATH'] = str(args.client_dir / 'lib') + ':' + str(args.client_dir / 'lib64') + ':' + os.environ.get('LD_LIBRARY_PATH', '')
    os.environ['NO_PROXY'] = '127.0.0.1,localhost,0.0.0.0'
    os.environ['no_proxy'] = os.environ['NO_PROXY']
    spec = importlib.util.spec_from_file_location('contest_runner', args.repo / '.github/script/seekdb/mysqltest_for_seekdb.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.MYSQLTEST_USER = 'admin'
    runner.MYSQLTEST_PASSWORD = 'admin'
    case_args = SimpleNamespace(seekdb=args.binary, obclient=client, mysqltest=mysqltest,
        host='127.0.0.1', port=args.port, base_dir=args.work / 'instance', work_dir=args.work)
    events = args.work / 'mock-events.jsonl'
    if events.exists():
        events.rename(args.work / ('mock-events-before-' + str(time.time_ns()) + '.jsonl'))
    mock_log = (args.work / 'mock.log').open('w')
    mock = subprocess.Popen([sys.executable, str(Path(__file__).with_name('mock_ai_service.py')),
        '--port', '8000', '--events', str(events)], stdout=mock_log, stderr=subprocess.STDOUT)
    results = []

    def query(statement, error=False):
        command = [str(client), '-h127.0.0.1', '-P' + str(args.port), '-uroot', '-Dtest',
                   '--batch', '--skip-column-names', '--raw', '--default-character-set=utf8mb4']
        result = subprocess.run(command, input='set names utf8mb4;\n' + statement + ';\n',
            text=True, encoding='utf-8', stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
        if error:
            assert result.returncode != 0, 'Expected SQL error: ' + statement
            return result.stderr
        assert result.returncode == 0, statement + '\n' + result.stderr
        return result.stdout.strip()

    def passed(name):
        results.append({'name': name, 'pass': True})
        print('PASS', name, flush=True)

    def model(name, kind, path, provider='openai'):
        query('call DBMS_AI_SERVICE.CREATE_AI_MODEL(' + sql_string(name) + ',' +
              sql_string(json.dumps({'type': kind, 'model_name': 'arbitrary-test-model'})) + ')')
        config = {'ai_model_name': name, 'scope': 'all', 'url': 'http://0.0.0.0:8000/' + path,
                  'provider': provider, 'access_key': '' if provider.lower() == 'ollama' else 'mock-key'}
        query('call DBMS_AI_SERVICE.CREATE_AI_MODEL_ENDPOINT(' + sql_string(name + '_ep') + ',' + sql_string(json.dumps(config)) + ')')

    try:
        for _ in range(100):
            if mock.poll() is not None:
                raise RuntimeError('Mock failed: ' + (args.work / 'mock.log').read_text())
            try:
                with socket.create_connection(('127.0.0.1', 8000), timeout=0.1):
                    break
            except OSError:
                time.sleep(0.05)
        deploy = args.repo / 'tools/deploy/mysql_test'
        sdb = args.repo / '.github/script/seekdb/sdb.py'
        runner.destroy_instance(sdb, case_args.base_dir, args.repo)
        runner.run_sdb(sdb, 'start', ('--binary', args.binary, '--base-dir', case_args.base_dir,
                       '--port', args.port), 'start seekdb', args.repo)
        runner.run_sdb(sdb, 'wait-ready', ('--client', client, '--base-dir', case_args.base_dir,
                       '--host', case_args.host, '--port', args.port, '--user', 'root',
                       '--timeout', '600'), 'wait for seekdb', args.repo)
        # Exercise the very first CALL before user/grant setup can warm up the
        # asynchronous system-package loader. Match the scoring server's 10s.
        cold_start = time.monotonic()
        cold = subprocess.run([str(client), '-h127.0.0.1', '-P' + str(args.port), '-uroot',
            '-Doceanbase', '-e', "set ob_query_timeout=10000000; call DBMS_AI_SERVICE.DROP_AI_MODEL('cold_start_absent_model')"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=20)
        elapsed = time.monotonic() - cold_start
        assert cold.returncode != 0 and '11118' in cold.stderr, cold.stderr
        assert elapsed < 10, 'Cold first CALL exceeded the scoring deadline: ' + str(elapsed)
        passed('cold first model DROP respects 10s timeout (%.3fs)' % elapsed)
        startup_log = (case_args.base_dir / 'log/seekdb.log').read_text(errors='replace')
        overlap = 'load all common sys package success!' not in startup_log
        if args.require_async_overlap:
            assert overlap, 'First CALL waited for all common packages to finish'
            passed('first CALL succeeds while other system packages are still loading')
        lifecycle = subprocess.run([str(client), '-h127.0.0.1', '-P' + str(args.port), '-uroot',
            '-Doceanbase', '-e', "set ob_query_timeout=10000000; "
            "call DBMS_AI_SERVICE.CREATE_AI_MODEL('cold_existing_model','{\"type\":\"completion\",\"model_name\":\"arbitrary-model\"}'); "
            "select 'cold_created'; "
            "call DBMS_AI_SERVICE.DROP_AI_MODEL('cold_existing_model'); "
            "select 'cold_dropped'; "
            "call DBMS_AI_SERVICE.DROP_AI_MODEL('cold_existing_model')"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=25)
        assert lifecycle.returncode != 0 and '11118' in lifecycle.stderr, lifecycle.stderr
        assert 'cold_created' in lifecycle.stdout and 'cold_dropped' in lifecycle.stdout, lifecycle.stdout
        passed('cold create and DROP existing model then DROP absent model with 10s timeout')
        if args.cold_start_only:
            (args.work / 'result.json').write_text(json.dumps({'pass': True, 'checks': results}, indent=2))
            return
        subprocess.run([str(client), '-h127.0.0.1', '-P' + str(args.port), '-uroot', '-Doceanbase',
                        '-e', "create database if not exists test; create user if not exists admin identified by 'admin'; grant all privileges on *.* to admin with grant option"], check=True)
        # The endpoint DDL suite also requires max_concurrency, a separate contest
        # task absent from this baseline. Task 1 endpoint cases are in enhancement.
        for case_name in ('ai_function_enhancement', 'ai_prompt', 'ai_model_ddl'):
            test = deploy / 'test_suite/ai_function/t' / (case_name + '.test')
            expected = deploy / 'test_suite/ai_function/r/mysql' / (case_name + '.result')
            case = runner.MysqltestCase('ai_function.' + case_name, test, expected)
            tmp = args.work / 'tmp' / case_name
            log = args.work / 'logs' / case_name
            tmp.mkdir(parents=True, exist_ok=True)
            log.mkdir(parents=True, exist_ok=True)
            code, output = runner.run_case(case_args, deploy, case, tmp, log)
            (log / 'mysqltest.log').write_text(output, encoding='utf-8')
            assert code == 0, 'Contest mysqltest failed: ' + case_name
            passed('contest ' + case_name)

        prompt = json.loads(query("select ai_prompt('{0}/{0}/{1}', json_array(1,true), json_object('k',2))"))
        assert prompt == {'args': [[1, True], {'k': 2}], 'template': '{0}/{0}/{1}'}
        passed('reported JSON prompt failure')
        model('reg_complete', 'completion', 'compatible-mode/v1/chat/completions')
        text = query("select ai_complete('reg_complete', ai_prompt('{0}::{0}', '世界'))")
        assert text == 'mock:世界::世界', repr(text)
        passed('repeated Unicode prompt expands without JSON quoting')
        query('create table ai_reg_lob(template longtext, content longtext, config json)')
        query("insert into ai_reg_lob values(concat('{0}',repeat('-尾',40000)),repeat('世',40000),json_object('temperature',0.2,'max_tokens',16))")
        assert query("select ai_complete('reg_complete',content,config) from ai_reg_lob") == 'mock:' + '世' * 40000
        assert query("select ai_complete('reg_complete',ai_prompt(template,content),config) from ai_reg_lob") == 'mock:' + '世' * 40000 + '-尾' * 40000
        passed('LONGTEXT template input and completion exceed 64 KiB without truncation')
        query("select ai_complete('reg_complete', ai_prompt('{2}', 'x'))", error=True)
        query("select ai_complete('reg_complete', ai_prompt('{999999999999999999999999}', 'x'))", error=True)
        passed('invalid placeholder bounds and overflow')
        model('reg_embed', 'dense_embedding', 'compatible-mode/v1/embeddings')
        for dimension in (1, 7, 64, 768):
            vector = json.loads(query("select ai_embed('reg_embed','dimension input',%d)" % dimension))
            assert len(vector) == dimension
        for invalid in ('0', '-1', '1.5', 'NULL'):
            query("select ai_embed('reg_embed','x',%s)" % invalid, error=True)
        passed('embedding dimensions and invalid dimension arguments')
        query('create table ai_reg_batch(id int primary key, content longtext)')
        values = [(i, None if i in (5, 17, 64) else 'entry-' + str(i) + '-世界') for i in range(70)]
        query('insert into ai_reg_batch values ' + ','.join('(%d,%s)' % (i, 'NULL' if text is None else sql_string(text)) for i, text in reversed(values)))
        def verify_rows(output, expected):
            lines = output.splitlines()
            assert len(lines) == len(expected), (len(lines), len(expected))
            for line, (index, text) in zip(lines, expected):
                actual_id, actual_vector = line.split('\t', 1)
                assert int(actual_id) == index
                if text is None:
                    assert actual_vector == 'NULL'
                else:
                    vector = json.loads(actual_vector)
                    assert len(vector) == 768
                    assert vector[0] == int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], 'big'), index
        verify_rows(query("select id,ai_embed('reg_embed',content) from ai_reg_batch order by id"), values)
        verify_rows(query("select id,ai_embed('reg_embed',content) from ai_reg_batch where id between 4 and 30 order by id limit 8"), values[4:12])
        passed('70 row shuffled embeddings preserve NULL filter LIMIT and row mapping')
        model('reg_rerank', 'rerank', 'v1/rerank', 'siliconflow')
        documents = [{'id': 'id-' + str(i), 'text': 'apple' if i == 45 else 'plain'} for i in range(55)]
        result = json.loads(query("select ai_rerank('reg_rerank','apple',%s,'text')" % sql_string(json.dumps(documents))))
        assert [row['id'] for row in result] == ['id-45'] + ['id-' + str(i) for i in range(55) if i != 45]
        passed('55 object rerank restores global ID and stable equal-score order')
        for bad in ('duplicate', 'dimension', 'element'):
            model('reg_bad_' + bad, 'dense_embedding', 'invalid-' + bad + '/v1/embeddings')
            if bad == 'duplicate':
                query("select ai_embed('reg_bad_duplicate',content) from ai_reg_batch where content is not null", error=True)
            else:
                query("select ai_embed('reg_bad_%s','bad-response',7)" % bad, error=True)
        passed('malformed provider responses return SQL errors without crashing')
        assert query('select 1') == '1'
        requests = [json.loads(line) for line in events.read_text().splitlines()]
        batches = [r['body']['input'] for r in requests if r['path'].endswith('/embeddings')]
        assert any(len(batch) > 1 for batch in batches), 'No actual multi-input embedding HTTP request observed'
        assert max(map(len, batches)) <= 32
        assert all(text is not None for batch in batches for text in batch)
        passed('HTTP evidence confirms true embedding batches excluding SQL NULL')
        (args.work / 'result.json').write_text(json.dumps({'pass': True, 'checks': results}, ensure_ascii=False, indent=2))
    finally:
        if mock.poll() is None:
            mock.terminate()
            mock.wait(timeout=10)
        mock_log.close()
        subprocess.run([sys.executable, str(args.repo / '.github/script/seekdb/sdb.py'),
            'stop', '--base-dir', str(case_args.base_dir)], check=False)


if __name__ == '__main__':
    main()
