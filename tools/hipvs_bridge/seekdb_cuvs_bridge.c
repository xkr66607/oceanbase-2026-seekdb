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
#include <string.h>

typedef struct {
  cuvsResources_t        res;
  cuvsCagraIndexParams_t ip;
  cuvsCagraIndex_t       idx;
  long n, dim;
  /* Searches on one resource/index are serialized; separate indexes are independent. */
  pthread_mutex_t search_mutex;
  cuvsCagraSearchParams_t sp;
  size_t default_itopk;
  cudaStream_t stream;
  float *dataset_device;
  size_t dataset_bytes;
  void *host_workspace;
  size_t host_bytes;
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

/* All transfers and CAGRA kernels share one explicit resource stream. */
static int sk_create_resources(sk_cuvs_index *h)
{
  if (cuvsResourcesCreate(&h->res) != CUVS_SUCCESS) return 1;
  if (cudaStreamCreateWithFlags(&h->stream, cudaStreamNonBlocking) != cudaSuccess) {
    cuvsResourcesDestroy(h->res); return 1;
  }
  if (cuvsStreamSet(h->res, h->stream) != CUVS_SUCCESS) {
    cuvsResourcesDestroy(h->res); cudaStreamDestroy(h->stream); return 1;
  }
  return 0;
}

static void sk_destroy_resources(sk_cuvs_index *h)
{
  cuvsResourcesDestroy(h->res);
  cudaStreamDestroy(h->stream);
}

static int sk_reserve_host(sk_cuvs_index *h, size_t bytes)
{
  if (h->host_bytes >= bytes) return 0;
  void *replacement = NULL;
  if (bytes < 4096) bytes = 4096;
  if (cudaMallocHost(&replacement, bytes) != cudaSuccess) return 1;
  if (h->host_workspace) cudaFreeHost(h->host_workspace);
  h->host_workspace = replacement;
  h->host_bytes = bytes;
  return 0;
}

static void sk_release_workspace(sk_cuvs_index *h, int release_all)
{
  if (h->host_workspace && (release_all || h->host_bytes > SK_CUVS_RETAIN_BYTES)) {
    cudaFreeHost(h->host_workspace);
    h->host_workspace = NULL; h->host_bytes = 0;
  }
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

void* seekdb_cuvs_build(const float* base, long n, long dim)
{
  size_t base_bytes;
  if (!base || n > UINT_MAX || sk_tensor_bytes(n, dim, sizeof(float), &base_bytes)) return NULL;
  sk_cuvs_index* h = (sk_cuvs_index*)calloc(1, sizeof(*h));
  if (!h) return NULL;
  if (sk_create_resources(h)) { free(h); return NULL; }

  DLManagedTensor dset = {0}; long ds[2] = {n, dim};
  dset.dl_tensor.data = (void*)base;
  dset.dl_tensor.device.device_type = kDLCPU; dset.dl_tensor.device.device_id = 0;
  dset.dl_tensor.ndim = 2;
  dset.dl_tensor.dtype.code = kDLFloat; dset.dl_tensor.dtype.bits = 32; dset.dl_tensor.dtype.lanes = 1;
  dset.dl_tensor.shape = ds; dset.dl_tensor.strides = 0; dset.dl_tensor.byte_offset = 0;

  if (cuvsCagraIndexParamsCreate(&h->ip) != CUVS_SUCCESS) goto fail_res;
  // Reuse the fixed library's progressive CAGRA search/optimize builder.
  // This is an experimental graph-construction choice; the search ABI and
  // search parameters below remain the same as the validated baseline.
  h->ip->build_algo = ITERATIVE_CAGRA_SEARCH;
  h->ip->graph_degree = 128;
  h->ip->intermediate_graph_degree = 256;
  h->ip->nn_descent_niter = 100;
  if (cuvsCagraIndexCreate(&h->idx)      != CUVS_SUCCESS) goto fail_ip;
  // Use the fixed library's device-input builder: upload FP32 exactly once and
  // retain it, since an aligned device dataset is referenced by the CAGRA index.
  h->dataset_bytes = base_bytes;
  if (cuvsRMMAlloc(h->res, (void**)&h->dataset_device, base_bytes) != CUVS_SUCCESS) goto fail_idx;
  if (cudaMemcpyAsync(h->dataset_device, base, base_bytes, cudaMemcpyHostToDevice, h->stream) != cudaSuccess) goto fail_idx;
  dset.dl_tensor.data = h->dataset_device;
  dset.dl_tensor.device.device_type = kDLCUDA;
  if (cuvsCagraBuild(h->res, h->ip, &dset, h->idx) != CUVS_SUCCESS ||
      cuvsStreamSync(h->res) != CUVS_SUCCESS) goto fail_idx;
  if (pthread_mutex_init(&h->search_mutex, NULL) != 0) goto fail_idx;
  h->n = n; h->dim = dim;
  return h;

fail_idx:
  cuvsStreamSync(h->res);
  cuvsCagraIndexDestroy(h->idx);
  if (h->dataset_device) cuvsRMMFree(h->res, h->dataset_device, h->dataset_bytes);
fail_ip:  cuvsCagraIndexParamsDestroy(h->ip);
fail_res: sk_destroy_resources(h); free(h);
  fprintf(stderr, "[seekdb_cuvs] build failed: %s\n", cuvsGetLastErrorText());
  return NULL;
}

int seekdb_cuvs_search(void* handle, const float* query, long nq, long topk,
                       unsigned int* out_ids, float* out_dist)
{
  sk_cuvs_index* h = (sk_cuvs_index*)handle;
  size_t query_bytes, neighbor_bytes, distance_bytes;
  if (!h || !query || !out_ids || topk > h->n ||
      sk_tensor_bytes(nq, h->dim, sizeof(float), &query_bytes) ||
      sk_tensor_bytes(nq, topk, sizeof(unsigned int), &neighbor_bytes) ||
      sk_tensor_bytes(nq, topk, sizeof(float), &distance_bytes)) return 1;
  if (query_bytes > SIZE_MAX - 15) return 1;
  const size_t ids_offset = (query_bytes + 15) & ~(size_t)15;
  if (neighbor_bytes > SIZE_MAX - ids_offset ||
      distance_bytes > SIZE_MAX - ids_offset - neighbor_bytes) return 1;
  const size_t distance_offset = ids_offset + neighbor_bytes;
  const size_t host_bytes = distance_offset + distance_bytes;
  if (pthread_mutex_lock(&h->search_mutex) != 0) return 1;
  int rc = 0;
  if (sk_reserve_host(h, host_bytes)) { rc=18; goto done; }
  if (sk_reserve(h->res, (void**)&h->query_buffer, &h->query_bytes, query_bytes)) { rc=10; goto done; }
  if (sk_reserve(h->res, (void**)&h->neighbor_buffer, &h->neighbor_bytes, neighbor_bytes)) { rc=11; goto done; }
  if (sk_reserve(h->res, (void**)&h->distance_buffer, &h->distance_bytes, distance_bytes)) { rc=12; goto done; }
  memcpy(h->host_workspace, query, query_bytes);
  if (cudaMemcpyAsync(h->query_buffer, h->host_workspace, query_bytes,
                      cudaMemcpyHostToDevice, h->stream) != cudaSuccess) { rc=13; goto done; }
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
      /* Reset per call: a previous larger k must not change later search quality/cost. */
      size_t required_itopk = (size_t)topk * 4;
      if (required_itopk < 512) required_itopk = 512;
      h->sp->itopk_size = required_itopk > h->default_itopk ? required_itopk : h->default_itopk;
      h->sp->search_width = 4;
    }
    cuvsFilter f; f.type=NO_FILTER; f.addr=(uintptr_t)0;
    if (cuvsCagraSearch(h->res, h->sp, h->idx, &qt, &nt, &dt, f) != CUVS_SUCCESS) { rc=15; goto done; }
    char *host = (char*)h->host_workspace;
    if (cudaMemcpyAsync(host + ids_offset, h->neighbor_buffer, neighbor_bytes,
                        cudaMemcpyDeviceToHost, h->stream) != cudaSuccess) { rc=16; goto done; }
    if (out_dist && cudaMemcpyAsync(host + distance_offset, h->distance_buffer, distance_bytes,
                                    cudaMemcpyDeviceToHost, h->stream) != cudaSuccess) { rc=17; goto done; }
    // One stream wait covers upload, the fixed CAGRA search, and both downloads.
    if (cuvsStreamSync(h->res) != CUVS_SUCCESS) { rc=19; goto done; }
    memcpy(out_ids, host + ids_offset, neighbor_bytes);
    if (out_dist) memcpy(out_dist, host + distance_offset, distance_bytes);
  }
done:
  // A failed API can have queued earlier work. Never free/reuse its host staging
  // buffers before the stream has finished accessing them.
  if (rc) cuvsStreamSync(h->res);
  sk_release_workspace(h, rc != 0);
  if (rc && h->sp) { cuvsCagraSearchParamsDestroy(h->sp); h->sp = NULL; }
  pthread_mutex_unlock(&h->search_mutex);
  if (rc) fprintf(stderr, "[seekdb_cuvs] search rc=%d: %s\n", rc, cuvsGetLastErrorText());
  return rc;
}

void seekdb_cuvs_free(void* handle)
{
  sk_cuvs_index* h = (sk_cuvs_index*)handle;
  if (!h) return;
  cuvsStreamSync(h->res);
  sk_release_workspace(h, 1);
  if (h->sp) cuvsCagraSearchParamsDestroy(h->sp);
  pthread_mutex_destroy(&h->search_mutex);
  cuvsCagraIndexDestroy(h->idx);
  if (h->dataset_device) cuvsRMMFree(h->res, h->dataset_device, h->dataset_bytes);
  cuvsCagraIndexParamsDestroy(h->ip);
  sk_destroy_resources(h);
  free(h);
}

int seekdb_cuvs_serialize(void* handle, const char* filename)
{
  sk_cuvs_index* index = (sk_cuvs_index*)handle;
  if (!index || !filename) return 1;
  if (cuvsCagraSerialize(index->res, filename, index->idx, true) != CUVS_SUCCESS) {
    fprintf(stderr, "[seekdb_cuvs] serialize failed: %s\n", cuvsGetLastErrorText());
    return 1;
  }
  return 0;
}

void* seekdb_cuvs_deserialize(const char* filename, long n, long dim)
{
  if (!filename || n <= 0 || dim <= 0) return NULL;
  sk_cuvs_index* index = (sk_cuvs_index*)calloc(1, sizeof(*index));
  if (!index) return NULL;
  if (sk_create_resources(index)) goto fail;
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
  if (cuvsStreamSync(index->res) != CUVS_SUCCESS ||
      pthread_mutex_init(&index->search_mutex, NULL) != 0) goto fail_idx;
  index->n = n;
  index->dim = dim;
  return index;
fail_idx:
  cuvsStreamSync(index->res);
  cuvsCagraIndexDestroy(index->idx);
fail_ip:
  cuvsCagraIndexParamsDestroy(index->ip);
fail_res:
  sk_destroy_resources(index);
fail:
  fprintf(stderr, "[seekdb_cuvs] deserialize failed: %s\n", cuvsGetLastErrorText());
  free(index);
  return NULL;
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
