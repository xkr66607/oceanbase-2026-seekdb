"""CUDA-only reference screen; this does not reproduce the AMD SQL evaluator."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import sysconfig
import time

if not os.environ.get('SPRINT_REFERENCE_ENV'):
    site = Path(sysconfig.get_path('purelib'))
    env = dict(os.environ, SPRINT_REFERENCE_ENV='1',
        LD_LIBRARY_PATH=':'.join(map(str, [*site.glob('nvidia/*/lib'),
            *site.glob('*/lib64'), *site.glob('*/lib')])),
        CUDA_PATH=str(site/'nvidia/cuda_runtime'),
        CUPY_CACHE_DIR=os.environ.get('CUPY_CACHE_DIR', str(Path.cwd()/'.cupy-cache')))
    os.execve(sys.executable, [sys.executable, *sys.argv], env)

import cupy as cp
import numpy as np
from cuvs.neighbors import cagra

p = argparse.ArgumentParser()
p.add_argument('--output', required=True)
p.add_argument('--queries', type=int, default=1024)
p.add_argument('--seed', type=int, default=202611043)
p.add_argument('--distributions', nargs='+',
    choices=['sphere256','gaussian256','anisotropic256','clusters256'],
    default=['sphere256','gaussian256','anisotropic256','clusters256'])
a = p.parse_args()
rng = np.random.default_rng(a.seed)
records = []
for distribution in a.distributions:
    base = rng.standard_normal((250000,256), dtype=np.float32)
    query = rng.standard_normal((a.queries,256), dtype=np.float32)
    if distribution == 'sphere256':
        base /= np.linalg.norm(base,axis=1)[:,None]
        query /= np.linalg.norm(query,axis=1)[:,None]
    elif distribution == 'anisotropic256':
        scale = np.geomspace(1,.03,256).astype(np.float32)
        base *= scale; query *= scale
    elif distribution == 'clusters256':
        centers = rng.standard_normal((64,256),dtype=np.float32)
        base += centers[rng.integers(0,64,len(base))]*.4
        query += centers[rng.integers(0,64,len(query))]*.4
    b64 = cp.asarray(base,dtype=cp.float64)
    norm = cp.sum(b64*b64,axis=1)
    truth = []
    for start in range(0,len(query),32):
        x = cp.asarray(query[start:start+32],dtype=cp.float64)
        d = norm[None,:]+cp.sum(x*x,axis=1)[:,None]-2*x@b64.T
        ids = cp.argpartition(d,99,axis=1)[:,:100]
        order = cp.argsort(cp.take_along_axis(d,ids,axis=1),axis=1)
        truth.extend(cp.asnumpy(cp.take_along_axis(ids,order,axis=1)).tolist())
    del b64,norm,x,d,ids,order
    cp.get_default_memory_pool().free_all_blocks()
    b,q = cp.asarray(base),cp.asarray(query)
    for label,iterations in [('parent',32),('candidate',16),('parent-repeat',32)]:
        began = time.perf_counter()
        index = cagra.build(cagra.IndexParams(build_algo='nn_descent',graph_degree=128,
            intermediate_graph_degree=128,nn_descent_niter=iterations),b)
        cp.cuda.runtime.deviceSynchronize()
        build = time.perf_counter()-began
        for k in (10,100):
            beam = (640 if k==10 else 1152) if label=='candidate' else (512 if k==10 else 1024)
            params = cagra.SearchParams(algo='multi_cta',itopk_size=beam,search_width=4)
            for _ in range(3): cagra.search(params,index,q[:1],k)
            cp.cuda.runtime.deviceSynchronize()
            hits = 0; began = time.perf_counter()
            for i in range(len(q)):
                _,found = cagra.search(params,index,q[i:i+1],k)
                row = cp.asnumpy(cp.asarray(found))[0]
                hits += len(set(map(int,row)) & set(truth[i][:k]))
            seconds = time.perf_counter()-began
            record = dict(distribution=distribution,rows=len(base),queries=len(q),seed=a.seed,
                label=label,iterations=iterations,beam=beam,k=k,build_seconds=build,
                query_seconds=seconds,qps=len(q)/seconds,recall=hits/(len(q)*k),
                platform='NVIDIA CUDA / cuVS25.10; NOT AMD',official_judge=False)
            records.append(record)
            Path(a.output).write_text(json.dumps(records,indent=2)+'\n')
            print(json.dumps(record),flush=True)
            del params
        del index
        gc.collect();cp.get_default_memory_pool().free_all_blocks()
    del b,q,base,query
    cp.get_default_memory_pool().free_all_blocks()
print('SPRINT_REFERENCE_COMPLETE',flush=True)
