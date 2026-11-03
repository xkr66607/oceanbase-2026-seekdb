#include "seekdb_cuvs_bridge.h"
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <set>
#include <thread>
#include <vector>

// Real-GPU regression: changing batch/k, optional distances, and concurrent callers.
int main(int argc, char **argv)
{
  const long n = 4096, dim = argc == 2 ? std::strtol(argv[1], nullptr, 10) : 32;
  if (dim <= 0 || dim > 4096) return 4;
  std::mt19937 generator(2026);
  std::uniform_real_distribution<float> random(-1.0f, 1.0f);
  std::vector<float> base(n * dim);
  for (float &v : base) v = random(generator);
  if (seekdb_cuvs_build(nullptr, n, dim) != nullptr) return 1;
  void *index = seekdb_cuvs_build(base.data(), n, dim);
  if (!index) return 2;
  std::atomic<int> errors{0};
  auto check = [&]() {
    for (int repeat = 0; repeat < 3; ++repeat) {
      for (long nq : {1L, 17L, 3L}) {
        for (long k : {10L, 100L, 10L}) {
          std::vector<unsigned> ids(nq * k);
          std::vector<float> distances(nq * k);
          float *out_distances = repeat == 1 ? nullptr : distances.data();
          if (seekdb_cuvs_search(index, base.data(), nq, k, ids.data(), out_distances)) {
            ++errors; continue;
          }
          for (long q = 0; q < nq; ++q) {
            std::set<unsigned> seen;
            if (ids[q*k] != static_cast<unsigned>(q)) ++errors;
            for (long j = 0; j < k; ++j) {
              const long offset = q*k+j;
              if (ids[offset] >= n || !seen.insert(ids[offset]).second) ++errors;
              if (out_distances && (!std::isfinite(distances[offset]) ||
                  (j && distances[offset] < distances[offset-1]))) ++errors;
            }
            if (out_distances && std::fabs(distances[q*k]) > 0.0001f) ++errors;
          }
        }
      }
    }
  };
  std::thread first(check), second(check);
  first.join(); second.join();
  unsigned ids[10];
  if (!seekdb_cuvs_search(index, base.data(), 0, 10, ids, nullptr)) ++errors;
  if (!seekdb_cuvs_search(index, base.data(), std::numeric_limits<long>::max(), 10, ids, nullptr)) ++errors;
  if (!seekdb_cuvs_search(index, base.data(), 1, n + 1, ids, nullptr)) ++errors;
  // Invalid calls must not poison the next valid query.
  if (seekdb_cuvs_search(index, base.data(), 1, 10, ids, nullptr) || ids[0] != 0) ++errors;
  seekdb_cuvs_free(index);
  std::printf("workspace GPU regression: errors=%d\n", errors.load());
  return errors ? 3 : 0;
}
