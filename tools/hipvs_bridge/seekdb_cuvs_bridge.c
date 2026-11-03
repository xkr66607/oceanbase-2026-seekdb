/* seekdb <-> hipVS bridge: plain-C CAGRA kNN; all cuVS/ROCm deps live here. */
#include "seekdb_cuvs_bridge.h"
#include <cuvs/core/c_api.h>
#include <cuvs/neighbors/cagra.h>
#include <dlpack/dlpack.h>
#ifdef __HIP_PLATFORM_AMD__
#include <cuvs/cuda_runtime.h>
#else
#include <cuda_runtime.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <limits.h>
#include <pthread.h>

#ifdef __HIP_PLATFORM_AMD__
/* LLVM OpenMP workers otherwise spin between the host and GPU phases of
 * hipVS graph construction. Use its documented passive waiting policy when
 * the application has not supplied a policy of its own. No thread-count,
 * graph, floating-point precision, or distance parameter is changed. */
__attribute__((constructor)) static void seekdb_cuvs_initialize_wait_policy(void)
{
  if (!getenv("KMP_BLOCKTIME") && !getenv("OMP_WAIT_POLICY")) {
    setenv("KMP_BLOCKTIME", "0", 0);
    setenv("OMP_WAIT_POLICY", "PASSIVE", 0);
  }
}
#endif

typedef struct {
  cuvsResources_t        res;
  cuvsCagraIndexParams_t ip;
  cuvsCagraIndex_t       idx;
  long n, dim;
  /* Searches on one resource/index are serialized; separate indexes are independent. */
  pthread_mutex_t search_mutex;
  cuvsCagraSearchParams_t sp;
  size_t default_itopk;
  float *query_buffer;
  unsigned int *neighbor_buffer;
  float *distance_buffer;
  size_t query_bytes, neighbor_bytes, distance_bytes;
} sk_cuvs_index;

/* Retain small SQL-search workspaces, but do not retain large batch allocations. */
#define SK_CUVS_RETAIN_BYTES (1024UL * 1024UL)

static int sk_tensor_bytes(long rows, long columns, size_t element, size_t *bytes)
{
  if (rows <= 0 || columns <= 0 || (size_t)rows > SIZE_MAX / (size_t)columns / element)
    return 1;
  *bytes = (size_t)rows * (size_t)columns * element;
  return 0;
}

static int sk_reserve(cuvsResources_t res, void **buffer, size_t *capacity, size_t bytes)
{
  if (*capacity >= bytes) return 0;
  void *replacement = NULL;
  if (cuvsRMMAlloc(res, &replacement, bytes) != CUVS_SUCCESS) return 1;
  if (*buffer) cuvsRMMFree(res, *buffer, *capacity);
  *buffer = replacement;
  *capacity = bytes;
  return 0;
}

static void sk_release_workspace(sk_cuvs_index *h, int release_all)
{
  if (h->query_buffer && (release_all || h->query_bytes > SK_CUVS_RETAIN_BYTES)) {
    cuvsRMMFree(h->res, h->query_buffer, h->query_bytes);
    h->query_buffer = NULL; h->query_bytes = 0;
  }
  if (h->neighbor_buffer && (release_all || h->neighbor_bytes > SK_CUVS_RETAIN_BYTES)) {
    cuvsRMMFree(h->res, h->neighbor_buffer, h->neighbor_bytes);
    h->neighbor_buffer = NULL; h->neighbor_bytes = 0;
  }
  if (h->distance_buffer && (release_all || h->distance_bytes > SK_CUVS_RETAIN_BYTES)) {
    cuvsRMMFree(h->res, h->distance_buffer, h->distance_bytes);
    h->distance_buffer = NULL; h->distance_bytes = 0;
  }
}

static void* sk_build_impl(const float* base, long n, long dim)
{
  size_t base_bytes;
  if (!base || n > UINT_MAX || sk_tensor_bytes(n, dim, sizeof(float), &base_bytes)) return NULL;
  sk_cuvs_index* h = (sk_cuvs_index*)calloc(1, sizeof(*h));
  if (!h) return NULL;
  if (cuvsResourcesCreate(&h->res) != CUVS_SUCCESS) { free(h); return NULL; }

  DLManagedTensor dset = {0}; long ds[2] = {n, dim};
  dset.dl_tensor.data = (void*)base;
  dset.dl_tensor.device.device_type = kDLCPU; dset.dl_tensor.device.device_id = 0;
  dset.dl_tensor.ndim = 2;
  dset.dl_tensor.dtype.code = kDLFloat; dset.dl_tensor.dtype.bits = 32; dset.dl_tensor.dtype.lanes = 1;
  dset.dl_tensor.shape = ds; dset.dl_tensor.strides = 0; dset.dl_tensor.byte_offset = 0;

  if (cuvsCagraIndexParamsCreate(&h->ip) != CUVS_SUCCESS) goto fail_res;
  h->ip->build_algo = NN_DESCENT;
  h->ip->graph_degree = 64;
  /* Use the vendor's sparse graph with wider independent MULTI_CTA traversal.
   * Keep NN-Descent iteration limits; graph and query budgets are tuned together. */
  h->ip->intermediate_graph_degree = 64;
  h->ip->nn_descent_niter = dim <= 128 ? 12 : 32;
  if (cuvsCagraIndexCreate(&h->idx)      != CUVS_SUCCESS) goto fail_ip;
  if (cuvsCagraBuild(h->res, h->ip, &dset, h->idx) != CUVS_SUCCESS) goto fail_idx;
  if (pthread_mutex_init(&h->search_mutex, NULL) != 0) goto fail_idx;
  h->n = n; h->dim = dim;
  return h;

fail_idx: cuvsCagraIndexDestroy(h->idx);
fail_ip:  cuvsCagraIndexParamsDestroy(h->ip);
fail_res: cuvsResourcesDestroy(h->res); free(h);
  fprintf(stderr, "[seekdb_cuvs] build failed: %s\n", cuvsGetLastErrorText());
  return NULL;
}

static int sk_search_impl(void* handle, const float* query, long nq, long topk,
                       unsigned int* out_ids, float* out_dist)
{
  sk_cuvs_index* h = (sk_cuvs_index*)handle;
  size_t query_bytes, neighbor_bytes, distance_bytes;
  if (!h || !query || !out_ids || topk > h->n || (uint64_t)topk > SIZE_MAX / 64 ||
      sk_tensor_bytes(nq, h->dim, sizeof(float), &query_bytes) ||
      sk_tensor_bytes(nq, topk, sizeof(unsigned int), &neighbor_bytes) ||
      sk_tensor_bytes(nq, topk, sizeof(float), &distance_bytes)) return 1;
  if (pthread_mutex_lock(&h->search_mutex) != 0) return 1;
  int rc = 0;
  if (sk_reserve(h->res, (void**)&h->query_buffer, &h->query_bytes, query_bytes)) { rc=10; goto done; }
  if (sk_reserve(h->res, (void**)&h->neighbor_buffer, &h->neighbor_bytes, neighbor_bytes)) { rc=11; goto done; }
  if (sk_reserve(h->res, (void**)&h->distance_buffer, &h->distance_bytes, distance_bytes)) { rc=12; goto done; }
  if (cudaMemcpy(h->query_buffer, query, query_bytes, cudaMemcpyDefault) != cudaSuccess) { rc=13; goto done; }
  {
    DLManagedTensor qt = {0}, nt, dt;
    long qs[2]={nq,h->dim}, nsh[2]={nq,topk}, dsh[2]={nq,topk};
    qt.dl_tensor.data=h->query_buffer; qt.dl_tensor.device.device_type=kDLCUDA; qt.dl_tensor.device.device_id=0;
    qt.dl_tensor.ndim=2; qt.dl_tensor.dtype.code=kDLFloat; qt.dl_tensor.dtype.bits=32; qt.dl_tensor.dtype.lanes=1;
    qt.dl_tensor.shape=qs; qt.dl_tensor.strides=0; qt.dl_tensor.byte_offset=0;
    nt=qt; nt.dl_tensor.data=h->neighbor_buffer; nt.dl_tensor.dtype.code=kDLUInt; nt.dl_tensor.shape=nsh;
    dt=qt; dt.dl_tensor.data=h->distance_buffer; dt.dl_tensor.dtype.code=kDLFloat; dt.dl_tensor.shape=dsh;
    if (!h->sp) {
      if (cuvsCagraSearchParamsCreate(&h->sp) != CUVS_SUCCESS) { rc=14; goto done; }
      h->default_itopk = h->sp->itopk_size;
    }
    {
      /* More independent CTAs compensate for the smaller outgoing graph and
       * expose enough parallelism for individual SQL probes. Budgets remain
       * warp-aligned and are reset on every call, including after large k. */
      const size_t coverage = 32;
      size_t required_itopk = ((size_t)topk * coverage + 1023) & ~(size_t)1023;
      if (required_itopk < 3072) required_itopk = 3072;
      h->sp->itopk_size = required_itopk > h->default_itopk ? required_itopk : h->default_itopk;
      h->sp->search_width = 4;
      h->sp->algo = MULTI_CTA;
    }
    cuvsFilter f; f.type=NO_FILTER; f.addr=(uintptr_t)0;
    if (cuvsCagraSearch(h->res, h->sp, h->idx, &qt, &nt, &dt, f) != CUVS_SUCCESS) { rc=15; goto done; }
    if (cudaMemcpy(out_ids, h->neighbor_buffer, neighbor_bytes, cudaMemcpyDefault) != cudaSuccess) { rc=16; goto done; }
    if (out_dist && cudaMemcpy(out_dist, h->distance_buffer, distance_bytes, cudaMemcpyDefault) != cudaSuccess) { rc=17; goto done; }
  }
done:
  sk_release_workspace(h, rc != 0);
  if (rc && h->sp) { cuvsCagraSearchParamsDestroy(h->sp); h->sp = NULL; }
  pthread_mutex_unlock(&h->search_mutex);
  if (rc) fprintf(stderr, "[seekdb_cuvs] search rc=%d: %s\n", rc, cuvsGetLastErrorText());
  return rc;
}

static void sk_free_impl(void* handle)
{
  sk_cuvs_index* h = (sk_cuvs_index*)handle;
  if (!h) return;
  sk_release_workspace(h, 1);
  if (h->sp) cuvsCagraSearchParamsDestroy(h->sp);
  pthread_mutex_destroy(&h->search_mutex);
  cuvsCagraIndexDestroy(h->idx);
  cuvsCagraIndexParamsDestroy(h->ip);
  cuvsResourcesDestroy(h->res);
  free(h);
}

static int sk_serialize_impl(void* handle, const char* filename)
{
  sk_cuvs_index* index = (sk_cuvs_index*)handle;
  if (!index || !filename) return 1;
  if (cuvsCagraSerialize(index->res, filename, index->idx, true) != CUVS_SUCCESS) {
    fprintf(stderr, "[seekdb_cuvs] serialize failed: %s\n", cuvsGetLastErrorText());
    return 1;
  }
  return 0;
}

static void* sk_deserialize_impl(const char* filename, long n, long dim)
{
  if (!filename || n <= 0 || dim <= 0) return NULL;
  sk_cuvs_index* index = (sk_cuvs_index*)calloc(1, sizeof(*index));
  if (!index) return NULL;
  if (cuvsResourcesCreate(&index->res) != CUVS_SUCCESS) goto fail;
  if (cuvsCagraIndexParamsCreate(&index->ip) != CUVS_SUCCESS) goto fail_res;
  if (cuvsCagraIndexCreate(&index->idx) != CUVS_SUCCESS) goto fail_ip;
  if (cuvsCagraDeserialize(index->res, filename, index->idx) != CUVS_SUCCESS) goto fail_idx;
  {
    int64_t actual_n = 0;
    int64_t actual_dim = 0;
    if (cuvsCagraIndexGetSize(index->idx, &actual_n) != CUVS_SUCCESS ||
        cuvsCagraIndexGetDims(index->idx, &actual_dim) != CUVS_SUCCESS ||
        actual_n != n || actual_dim != dim) {
      fprintf(stderr, "[seekdb_cuvs] snapshot shape mismatch: %ld x %ld, expected %ld x %ld\n",
              (long)actual_n, (long)actual_dim, n, dim);
      goto fail_idx;
    }
  }
  if (pthread_mutex_init(&index->search_mutex, NULL) != 0) goto fail_idx;
  index->n = n;
  index->dim = dim;
  return index;
fail_idx:
  cuvsCagraIndexDestroy(index->idx);
fail_ip:
  cuvsCagraIndexParamsDestroy(index->ip);
fail_res:
  cuvsResourcesDestroy(index->res);
fail:
  fprintf(stderr, "[seekdb_cuvs] deserialize failed: %s\n", cuvsGetLastErrorText());
  free(index);
  return NULL;
}


/* Keep all calls for an index on one 32MB-stack GPU thread. */
enum sk_operation { SK_BUILD, SK_LOAD, SK_SEARCH, SK_SAVE, SK_FREE };
typedef struct sk_job {
  enum sk_operation operation;
  const float *base, *query;
  const char *filename;
  long n, dim, nq, topk;
  unsigned int *ids;
  float *distances;
  int rc, done;
  struct sk_job *next;
} sk_job;

typedef struct {
  pthread_t thread;
  pthread_mutex_t mutex;
  pthread_cond_t available, completed;
  sk_job *head, *tail;
  int stopping;
  void *index;
} sk_executor;

static void* sk_executor_main(void *argument)
{
  sk_executor *e = (sk_executor*)argument;
  pthread_mutex_lock(&e->mutex);
  for (;;) {
    while (!e->head && !e->stopping) pthread_cond_wait(&e->available, &e->mutex);
    if (!e->head) break;
    sk_job *job = e->head;
    e->head = job->next;
    if (!e->head) e->tail = NULL;
    pthread_mutex_unlock(&e->mutex);
    switch (job->operation) {
      case SK_BUILD:
        e->index = sk_build_impl(job->base, job->n, job->dim);
        job->rc = e->index ? 0 : 1;
        break;
      case SK_LOAD:
        e->index = sk_deserialize_impl(job->filename, job->n, job->dim);
        job->rc = e->index ? 0 : 1;
        break;
      case SK_SEARCH:
        job->rc = sk_search_impl(e->index, job->query, job->nq, job->topk, job->ids, job->distances);
        break;
      case SK_SAVE:
        job->rc = sk_serialize_impl(e->index, job->filename);
        break;
      case SK_FREE:
        sk_free_impl(e->index); e->index = NULL; job->rc = 0;
        break;
    }
    pthread_mutex_lock(&e->mutex);
    job->done = 1;
    pthread_cond_broadcast(&e->completed);
    /* Do not access job after broadcasting: the caller owns its storage. */
  }
  pthread_mutex_unlock(&e->mutex);
  return NULL;
}

static sk_executor* sk_executor_create(void)
{
  sk_executor *e = (sk_executor*)calloc(1, sizeof(*e));
  if (!e) return NULL;
  if (pthread_mutex_init(&e->mutex, NULL)) goto fail;
  if (pthread_cond_init(&e->available, NULL)) goto fail_mutex;
  if (pthread_cond_init(&e->completed, NULL)) goto fail_available;
  {
    pthread_attr_t attributes;
    if (pthread_attr_init(&attributes)) goto fail_completed;
    int rc = pthread_attr_setstacksize(&attributes, 32UL * 1024UL * 1024UL);
    if (!rc) rc = pthread_create(&e->thread, &attributes, sk_executor_main, e);
    pthread_attr_destroy(&attributes);
    if (!rc) return e;
  }
fail_completed: pthread_cond_destroy(&e->completed);
fail_available: pthread_cond_destroy(&e->available);
fail_mutex: pthread_mutex_destroy(&e->mutex);
fail: free(e); return NULL;
}

static int sk_executor_call(sk_executor *e, sk_job *job)
{
  if (!e) return 1;
  job->next = NULL; job->done = 0; job->rc = 1;
  pthread_mutex_lock(&e->mutex);
  if (e->stopping) { pthread_mutex_unlock(&e->mutex); return 1; }
  if (e->tail) e->tail->next = job; else e->head = job;
  e->tail = job;
  pthread_cond_signal(&e->available);
  while (!job->done) pthread_cond_wait(&e->completed, &e->mutex);
  int rc = job->rc;
  pthread_mutex_unlock(&e->mutex);
  return rc;
}

static void sk_executor_destroy(sk_executor *e)
{
  pthread_mutex_lock(&e->mutex);
  e->stopping = 1;
  pthread_cond_signal(&e->available);
  pthread_mutex_unlock(&e->mutex);
  pthread_join(e->thread, NULL);
  pthread_cond_destroy(&e->completed);
  pthread_cond_destroy(&e->available);
  pthread_mutex_destroy(&e->mutex);
  free(e);
}

void* seekdb_cuvs_build(const float *base, long n, long dim)
{
  size_t bytes;
  if (!base || n > UINT_MAX || sk_tensor_bytes(n, dim, sizeof(float), &bytes)) return NULL;
  sk_executor *e = sk_executor_create();
  if (!e) return NULL;
  sk_job job = {SK_BUILD}; job.base = base; job.n = n; job.dim = dim;
  if (sk_executor_call(e, &job)) { sk_executor_destroy(e); return NULL; }
  return e;
}

void* seekdb_cuvs_deserialize(const char *filename, long n, long dim)
{
  if (!filename || n <= 0 || dim <= 0) return NULL;
  sk_executor *e = sk_executor_create();
  if (!e) return NULL;
  sk_job job = {SK_LOAD}; job.filename = filename; job.n = n; job.dim = dim;
  if (sk_executor_call(e, &job)) { sk_executor_destroy(e); return NULL; }
  return e;
}

int seekdb_cuvs_search(void *handle, const float *query, long nq, long topk,
                       unsigned int *out_ids, float *out_dist)
{
  sk_job job = {SK_SEARCH}; job.query = query; job.nq = nq;
  job.topk = topk; job.ids = out_ids; job.distances = out_dist;
  return sk_executor_call((sk_executor*)handle, &job);
}

int seekdb_cuvs_serialize(void *handle, const char *filename)
{
  sk_job job = {SK_SAVE}; job.filename = filename;
  return sk_executor_call((sk_executor*)handle, &job);
}

void seekdb_cuvs_free(void *handle)
{
  if (!handle) return;
  sk_executor *e = (sk_executor*)handle;
  sk_job job = {SK_FREE};
  sk_executor_call(e, &job);
  sk_executor_destroy(e);
}

int seekdb_cuvs_cagra_knn(const float* base, long n, long dim,
                          const float* query, long nq, long topk,
                          unsigned int* out_ids)
{
  void* h = seekdb_cuvs_build(base, n, dim);
  if (!h) return 10;
  int rc = seekdb_cuvs_search(h, query, nq, topk, out_ids, NULL);
  seekdb_cuvs_free(h);
  return rc;
}
