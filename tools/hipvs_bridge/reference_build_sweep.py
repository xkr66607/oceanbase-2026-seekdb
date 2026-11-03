"""Paired CUDA reference screening. NOT AMD, SQL, or official validation."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

if not os.environ.get('FRONTIER_ENV'):
    site = Path(sys.prefix) / 'lib/python3.12/site-packages'
    env = dict(os.environ, FRONTIER_ENV='1',
        LD_LIBRARY_PATH=':'.join(map(str, [*site.glob('nvidia/*/lib'), *site.glob('*/lib64'), *site.glob('*/lib') ])),
        CUDA_PATH=str(site / 'nvidia/cuda_runtime'),
        CUPY_CACHE_DIR=os.environ.get('CUPY_CACHE_DIR', str(Path.cwd()/'.cupy-cache')))
    os.execve(sys.executable, [sys.executable, *sys.argv], env)

import cupy as cp
import numpy as np
from cuvs.neighbors import cagra

p = argparse.ArgumentParser()
p.add_argument('--output', required=True)
p.add_argument('--data', required=True, help='Folder containing sift-base.npy and sift-query.npy')
p.add_argument('--queries', type=int, default=512)
p.add_argument('--seed', type=int, default=202611031)
p.add_argument('--conservative', action='store_true')
p.add_argument('--aggressive', action='store_true')
p.add_argument('--lowdim-budget', action='store_true')
p.add_argument('--test-budget', type=int, default=256)
p.add_argument('--distributions', nargs='+', default=['sift128','sphere256','gaussian256','anisotropic256','clusters256'])
a = p.parse_args()
rng = np.random.default_rng(a.seed)
reports = []
root = Path(a.data)

# Warm vendor initialization separately; paired builds below contain no overlap.
warm = cp.asarray(rng.standard_normal((2048,128), dtype=np.float32))
idx = cagra.build(cagra.IndexParams(build_algo='nn_descent', graph_degree=128,
    intermediate_graph_degree=256, nn_descent_niter=12), warm)
cp.cuda.runtime.deviceSynchronize()
del idx, warm

for distribution in a.distributions:
    if distribution == 'sift128':
        base = np.load(root/'sift-base.npy')[:250000]
        query = np.load(root/'sift-query.npy')[:a.queries]
    else:
        dimension = 128 if distribution.endswith('128') else 256
        base = rng.standard_normal((250000,dimension), dtype=np.float32)
        query = rng.standard_normal((a.queries,dimension), dtype=np.float32)
        if distribution.startswith('sphere'):
            base /= np.linalg.norm(base, axis=1)[:,None]
            query /= np.linalg.norm(query, axis=1)[:,None]
        elif distribution == 'anisotropic256':
            scale = np.geomspace(1., .03,256).astype(np.float32)
            base *= scale
            query *= scale
        elif distribution == 'clusters256':
            centers = rng.standard_normal((64,256), dtype=np.float32)
            base += centers[rng.integers(0,64,len(base))]*.4
            query += centers[rng.integers(0,64,len(query))]*.4
    b, q = cp.asarray(base), cp.asarray(query)
    b64 = b.astype(cp.float64)
    norm = cp.sum(b64*b64,axis=1)
    truth = []
    for start in range(0,len(q),32):
        x = q[start:start+32].astype(cp.float64)
        d = norm[None,:]+cp.sum(x*x,axis=1)[:,None]-2*x@b64.T
        ids = cp.argpartition(d,99,axis=1)[:,:100]
        order = cp.argsort(cp.take_along_axis(d,ids,axis=1),axis=1)
        truth.extend(cp.asnumpy(cp.take_along_axis(ids,order,axis=1)).tolist())
    del b64,norm,x,d,ids,order
    cp.get_default_memory_pool().free_all_blocks()
    current_iterations = 12 if base.shape[1] <=128 else 32
    configs = [('current',256,current_iterations), ('inter192-nn16',192,16),
        ('inter160-nn16',160,16), ('inter160-nn12',160,12), ('current-repeat',256,current_iterations)]
    if a.conservative:
        configs = [('current',256,current_iterations), ('inter192-same-nn',192,current_iterations),
            ('inter160-same-nn',160,current_iterations), ('current-repeat',256,current_iterations)]
    if a.aggressive:
        configs = [('current',256,current_iterations), ('inter160-same-nn',160,current_iterations),
            ('inter128-same-nn',128,current_iterations), ('current-repeat',256,current_iterations)]
    if a.lowdim_budget:
        configs = [('current',256,current_iterations), ('inter128-beam512',128,current_iterations),
            ('inter128-beam'+str(a.test_budget),128,current_iterations), ('current-repeat',256,current_iterations)]
    for label,inter,iters in configs:
        cp.cuda.runtime.deviceSynchronize()
        began = time.perf_counter()
        idx = cagra.build(cagra.IndexParams(build_algo='nn_descent',graph_degree=128,
            intermediate_graph_degree=inter,nn_descent_niter=iters),b)
        cp.cuda.runtime.deviceSynchronize()
        build_seconds = time.perf_counter()-began
        for k in (10,100):
            beam = 1024 if base.shape[1]>128 and k==100 else 512
            if a.lowdim_budget and label=='inter128-beam'+str(a.test_budget):
                beam = a.test_budget
            params = cagra.SearchParams(itopk_size=beam,search_width=4,algo='multi_cta')
            for _ in range(3):
                cagra.search(params,idx,q[:1],k)
            cp.cuda.runtime.deviceSynchronize()
            recalled = 0
            elapsed = []
            for i in range(len(q)):
                began = time.perf_counter()
                distances,found = cagra.search(params,idx,q[i:i+1],k)
                row = cp.asnumpy(cp.asarray(found))[0]
                elapsed.append(time.perf_counter()-began)
                assert len(set(map(int,row)))==k and np.all(row<len(base))
                recalled += len(set(map(int,row)) & set(truth[i][:k]))
            item = dict(distribution=distribution,rows=len(base),dimension=base.shape[1],queries=len(q),
                seed=a.seed,label=label,intermediate_graph_degree=inter,graph_degree=128,
                iterations=iters,beam=beam,k=k,build_seconds=build_seconds,
                recall=recalled/(len(q)*k),query_seconds=sum(elapsed),qps=len(q)/sum(elapsed),
                p99_query_seconds=float(np.quantile(elapsed,.99)),max_query_seconds=max(elapsed),
                platform='NVIDIA RTX4070 Laptop; cuVS25.10; NOT AMD',official_judge=False)
            reports.append(item)
            Path(a.output).write_text(json.dumps(reports,indent=2)+'\n')
            print(json.dumps(item),flush=True)
            del params
        del idx
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
    del b,q,base,query
    cp.get_default_memory_pool().free_all_blocks()
print('BUILD_FRONTIER_COMPLETE',flush=True)
