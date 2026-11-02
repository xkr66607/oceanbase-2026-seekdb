"""NVIDIA cuVS reference experiment; NOT AMD or hidden-judge validation."""
import gc
import json
from pathlib import Path
import time
import argparse
import os
import sys
if not os.environ.get('RECALL_REPAIR_ENV'):
    site = Path(sys.prefix)/'lib/python3.12/site-packages'
    env = dict(os.environ, RECALL_REPAIR_ENV='1',
        LD_LIBRARY_PATH=':'.join(str(p) for p in (list((site/'nvidia').glob('*/lib')) + list(site.glob('lib*/lib')))),
        CUDA_PATH=str(site/'nvidia/cuda_runtime'),
        CUPY_CACHE_DIR=os.environ.get('CUPY_CACHE_DIR',str(Path.cwd()/'.cupy-cache')))
    os.execve(sys.executable, [sys.executable, *sys.argv], env)
import numpy as np
import cupy as cp
from cuvs.neighbors import cagra

p=argparse.ArgumentParser()
p.add_argument('--rows',type=int,default=100000)
p.add_argument('--queries',type=int,default=512)
p.add_argument('--distributions',nargs='+',default=['sphere256','gaussian256','anisotropic256','clusters256'])
p.add_argument('--output',default='recall-repair-reference.json')
a=p.parse_args()
output = Path(a.output)
results = []
rng = np.random.default_rng(917534)
for distribution in a.distributions:
    base = rng.standard_normal((a.rows, 256), dtype=np.float32)
    query = rng.standard_normal((a.queries, 256), dtype=np.float32)
    if distribution == 'sphere256':
        base /= np.linalg.norm(base, axis=1)[:, None]
        query /= np.linalg.norm(query, axis=1)[:, None]
    elif distribution == 'anisotropic256':
        scale = np.geomspace(1., .03, 256).astype(np.float32)
        base *= scale
        query *= scale
    elif distribution == 'clusters256':
        centers = rng.standard_normal((64, 256), dtype=np.float32)
        base += centers[rng.integers(0, 64, len(base))] * .4
        query += centers[rng.integers(0, 64, len(query))] * .4
    b = cp.asarray(base)
    q = cp.asarray(query)
    b64 = b.astype(cp.float64)
    norm = cp.sum(b64*b64, axis=1)
    truth = []
    for start in range(0, len(q), 32):
        x = q[start:start+32].astype(cp.float64)
        distances = norm[None, :] + cp.sum(x*x, axis=1)[:, None] - 2*x@b64.T
        selected = cp.argpartition(distances, 99, axis=1)[:, :100]
        truth.extend(cp.asnumpy(selected).tolist())
    del b64, norm, x, distances, selected
    cp.get_default_memory_pool().free_all_blocks()
    for iterations in (32, 64, 100):
        index = cagra.build(cagra.IndexParams(build_algo='nn_descent', graph_degree=128,
            intermediate_graph_degree=256, nn_descent_niter=iterations), b)
        cp.cuda.runtime.deviceSynchronize()
        for beam, algo in ((512, 'single_cta'), (512, 'multi_cta'),
                           (1024, 'multi_cta'), (2048, 'multi_cta')):
            params = cagra.SearchParams(itopk_size=beam, search_width=4, algo=algo)
            neighbors = []
            began = time.perf_counter()
            for i in range(len(q)):
                _, found = cagra.search(params, index, q[i:i+1], 100)
                neighbors.append(cp.asnumpy(cp.asarray(found))[0])
            recall = sum(len(set(row.tolist()) & set(gt)) for row, gt in zip(neighbors, truth))/(len(q)*100)
            result = dict(distribution=distribution, rows=len(base), dimension=256, queries=len(q),
                iterations=iterations, beam=beam, algo=algo, recall100=recall,
                reference_query_seconds=time.perf_counter()-began,
                platform='NVIDIA RTX4070 Laptop; cuVS25.10; not AMD', official_judge=False)
            results.append(result)
            output.write_text(json.dumps(results, indent=2))
            print(json.dumps(result), flush=True)
        del index
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
    del b, q, base, query
    cp.get_default_memory_pool().free_all_blocks()
del params
print('REFERENCE_SWEEP_COMPLETE', flush=True)
