"""Paired real AMD bridge and SQL validation; not the official hidden evaluator.

Run in the official seekdb-hipvs image with bench_bridge.py, sql_lifecycle.py,
sql_end_to_end.py and compiled parent/ and sparse64/ libraries under --root.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits
import bench_bridge


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--wait-pid', type=int)
    p.add_argument('--skip-sql', action='store_true')
    p.add_argument('--reuse-data', action='store_true')
    p.add_argument('--seed', type=int, default=202611037)
    a = p.parse_args()
    root = a.root.resolve()
    results = root/'worker-final-results'
    results.mkdir(exist_ok=True)
    data = root/'data'
    data.mkdir(exist_ok=True)
    env = dict(os.environ, LD_LIBRARY_PATH='/opt/hipvs/lib:/opt/rocm/lib', OPENBLAS_NUM_THREADS='1')
    for key in ('OMP_NUM_THREADS', 'OMP_WAIT_POLICY', 'KMP_BLOCKTIME'):
        env.pop(key, None)

    if a.wait_pid:
        deadline = time.monotonic()+1800
        while Path(f'/proc/{a.wait_pid}/stat').exists():
            if Path(f'/proc/{a.wait_pid}/stat').read_text().split()[2] == 'Z':
                break
            if time.monotonic() > deadline:
                raise TimeoutError('full compilation did not complete')
            time.sleep(1)
        assert 'FULL_BUILD_PASS' in (root/'compile-full.log').read_text(), 'full build failed'
    print('NO_COMPILATION_OVERLAP', flush=True)

    def call(command, tag, timeout=900):
        print('START', tag, flush=True)
        with (results/(tag+'.log')).open('w') as log:
            process = subprocess.run(list(map(str, command)), cwd=root, env=env,
                                     stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
        if process.returncode:
            print((results/(tag+'.log')).read_text(errors='replace')[-5000:], flush=True)
        assert process.returncode == 0, (tag, process.returncode)
        print('PASS', tag, flush=True)

    candidate = root/'worker64final'
    source_sha = hashlib.sha256((candidate/'seekdb_cuvs_bridge.c').read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    assert source_sha == 'eb0660f84c1d6ecc0041264ec5f44a5275ceb29da87d1ebefd668855985b3b67'
    api_records = []
    for fixture in ('workspace', 'persistence'):
        target = candidate/('test_'+fixture)
        call(['g++', '-std=c++17', '-O2', '-pthread', '-I'+str(candidate),
              candidate/('test_'+fixture+'.cpp'), '-L'+str(candidate), '-lseekdb_cuvs_bridge',
              '-Wl,-rpath,'+str(candidate), '-o', target], 'compile-test-'+fixture)
        if fixture == 'workspace':
            for dimension in (32, 128, 256):
                tag = 'workspace-'+str(dimension)
                call([target, str(dimension)], tag)
                api_records.append(tag)
        else:
            for action in ('write', 'read'):
                tag = 'persistence-'+action
                call([target, action, candidate/'test.cagra'], tag)
                api_records.append(tag)

    distributions = ['sift', 'sphere256-confirm', 'gaussian256-confirm',
                     'anisotropic256-confirm', 'clusters256-confirm',
                     'sphere128-confirm', 'gaussian128-confirm']
    manifest = []
    for index, distribution in enumerate(distributions):
        if distribution != 'sift' and not a.reuse_data:
            dim = 128 if '128' in distribution else 256
            rng = np.random.default_rng(a.seed+index)
            b = rng.standard_normal((250000, dim), dtype=np.float32)
            q = rng.standard_normal((1024, dim), dtype=np.float32)
            if distribution.startswith('sphere'):
                b /= np.linalg.norm(b, axis=1)[:, None]
                q /= np.linalg.norm(q, axis=1)[:, None]
            elif distribution.startswith('anisotropic'):
                scale = np.geomspace(1., .03, dim).astype(np.float32)
                b *= scale
                q *= scale
            elif distribution.startswith('clusters'):
                centers = rng.standard_normal((64, dim), dtype=np.float32)
                b += centers[rng.integers(0, 64, len(b))]*.4
                q += centers[rng.integers(0, 64, len(q))]*.4
            with threadpool_limits(limits=8, user_api='blas'):
                gt = bench_bridge.ground_truth(b, q)
            for name, array in (('base', b), ('query', q), ('gt', gt)):
                np.save(data/(distribution+'-'+name+'.npy'), array)
            del b, q, gt
            gc.collect()
        manifest.append(dict(dataset=distribution, seed=None if distribution=='sift' else a.seed+index,
            base_sha256=hashlib.sha256((data/(distribution+'-base.npy')).read_bytes()).hexdigest(),
            queries=4096 if distribution=='sift' else 1024))
        print('DATA_READY', distribution, flush=True)
    (results/'data-manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')

    records = []
    summaries = []
    def throughput(record, k):
        seconds = record['search'][str(k)]['seconds']
        return record['query_count']*len(seconds)/sum(seconds)
    oracle = root/'resource-results'
    oracle.mkdir(exist_ok=True)
    for distribution in distributions:
        if not (oracle/(distribution+'-frozen.json')).exists():
            call([sys.executable,root/'monitor_gpu.py',oracle/(distribution+'-frozen-memory.json'),
                root/'bench_bridge.py','--library',root/'frozen/libseekdb_cuvs_bridge.so',
                '--base',data/(distribution+'-base.npy'),'--query',data/(distribution+'-query.npy'),
                '--truth',data/(distribution+'-gt.npy'),'--queries','4096' if distribution=='sift' else '1024',
                '--repeats','1','--output',oracle/(distribution+'-frozen.json')], 'frozen-'+distribution)
        current = []
        for label, variant in [('parent-before','parent'), ('candidate','worker64final'), ('parent-after','parent')]:
            tag = distribution+'-'+label
            output = results/(tag+'.json')
            command = [sys.executable, root/'bench_bridge.py', '--library', root/variant/'libseekdb_cuvs_bridge.so',
                '--base', data/(distribution+'-base.npy'), '--query', data/(distribution+'-query.npy'),
                '--truth', data/(distribution+'-gt.npy'), '--queries', '4096' if distribution=='sift' else '1024',
                '--repeats', '3', '--latencies', '--output', output]
            if label == 'candidate':
                command += ['--snapshot', root/(distribution+'-candidate.cagra')]
            call(command, tag)
            r = json.loads(output.read_text())
            r.update(dataset=distribution, label=label, platform='AMD gfx1100 ROCm7.2.4 fixed hipVS')
            current.append(r)
            records.append(r)
            (results/'bridge-results.json').write_text(json.dumps(records, indent=2)+'\n')
            print('BRIDGE', distribution, label, r['build_seconds'],
                  {k:(v['recall'],throughput(r,k)) for k,v in r['search'].items()}, flush=True)
        before, new, after = current
        summary = dict(dataset=distribution, build_ratio=(before['build_seconds']+after['build_seconds'])/2/new['build_seconds'])
        for k in (10,100):
            delta = new['search'][str(k)]['recall']-max(x['search'][str(k)]['recall'] for x in (before,after))
            qps_ratio = throughput(new,k)/((throughput(before,k)+throughput(after,k))/2)
            frozen = json.loads((root/'resource-results'/(distribution+'-frozen.json')).read_text())
            frozen_delta = new['search'][str(k)]['recall']-frozen['search'][str(k)]['recall']
            summary[str(k)] = dict(recall_delta_vs_parent=delta, recall_delta_vs_frozen=frozen_delta, query_ratio=qps_ratio)
            assert frozen_delta >= -.005, summary
            assert delta >= -.005, summary
            absolute = .95 if distribution=='sift' or '128' in distribution else (.90 if k==10 else .85)
            assert new['search'][str(k)]['recall'] >= absolute, summary
        summaries.append(summary)
        (results/'bridge-summary.json').write_text(json.dumps(summaries, indent=2)+'\n')
        print('PAIR_SUMMARY', json.dumps(summary), flush=True)

    memory_records = []
    for distribution in distributions:
        tag='memory-final-'+distribution
        call([sys.executable,root/'monitor_gpu.py',results/(tag+'.json'),root/'bench_bridge.py',
            '--library',candidate/'libseekdb_cuvs_bridge.so',
            '--base',data/(distribution+'-base.npy'),'--query',data/(distribution+'-query.npy'),
            '--truth',data/(distribution+'-gt.npy'),'--queries','64','--repeats','1',
            '--output',results/(tag+'-bridge.json')],tag)
        mem=json.loads((results/(tag+'.json')).read_text())
        baseline=json.loads((root/'resource-results'/(distribution+'-frozen-memory.json')).read_text())
        ratio=mem['peak_device_used_bytes']/baseline['peak_device_used_bytes']
        assert ratio<=1.25 and mem['peak_device_used_bytes']<=45*1024**3 and mem['max_process_rss_kib']<=96*1024**2
        memory_records.append(dict(dataset=distribution,sampled_gpu_peak_ratio=ratio,measurement=mem))
        (results/'memory-summary.json').write_text(json.dumps(memory_records,indent=2)+'\n')
        print('FINAL_MEMORY',distribution,ratio,flush=True)

    observer = root/'source/build_release/src/observer/seekdb'
    if not a.skip_sql:
        call([sys.executable,root/'sql_lifecycle.py','--observer',observer,'--library',candidate/'libseekdb_cuvs_bridge.so',
              '--root',root/'sql-lifecycle-sparse64','--data',data,'--output',results/'sql-lifecycle.json'], 'sql-lifecycle', 1200)
        for distribution in ('sift','sphere256-confirm'):
            for label,variant in [('parent-before','parent'),('candidate','worker64final'),('parent-after','parent')]:
                tag='sql-final-'+distribution+'-'+label
                call([sys.executable,root/'sql_end_to_end.py','--observer',observer,
                      '--library',root/variant/'libseekdb_cuvs_bridge.so','--root',root/tag,
                      '--data',data,'--dataset',distribution,'--label',label,'--queries','4096' if distribution=='sift' else '1024',
                      '--output',results/(tag+'.json')], tag, 1800)
    (results/'completion.json').write_text(json.dumps(dict(source_sha256=source_sha,api_checks=api_records,
        official_judge=False,actual_hidden_data_tested=False,sql_tested=not a.skip_sql),indent=2)+'\n')
    print('AMD_WORKER64_FINAL_VALIDATION_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
