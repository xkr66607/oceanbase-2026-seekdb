#pragma once

#include "db.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <queue>
#include <tuple>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#define MVD_X86 1
#include <immintrin.h>
#else
#define MVD_X86 0
#endif

namespace mvd {

// Disposable snapshot of committed rows; the journal remains the source of truth.
//
// Exact queries run a fused row-major prefilter. A row's coordinates are
// contiguous, so the sweep reads one sequential stream and subtracts and
// accumulates eight dimensions per instruction. The resulting float32 squared
// distance is tested against a running threshold immediately, and only survivors
// are re-scored with the scalar double summation the SQL evaluator uses, so the
// emitted order equals the exact order as long as the true top-K lies inside the
// (much larger) survivor set.
//
// Approximate queries keep the median-partitioned depth-first search.
class VectorIndex {
public:
    VectorIndex(std::size_t column, std::size_t primary) : column_(column), primary_(primary) {}

    bool add(Row&& row, std::size_t budget) {
        std::size_t bytes = sizeof(Row) + row.capacity() * sizeof(Value);
        for (const auto& v : row) {
            if (auto* text = std::get_if<std::string>(&v)) bytes += text->capacity() + 1;
            if (auto* vec = std::get_if<Vector>(&v)) bytes += vec->capacity() * sizeof(float);
        }
        bytes += sizeof(Row);
        const auto& vector = std::get<Vector>(row[column_]);
        bytes += vector.size() * sizeof(float) + sizeof(std::int64_t);
        if (bytes > budget - bytes_) return false;
        bytes_ += bytes;
        rows_.push_back(std::move(row));
        return true;
    }

    std::size_t bytes() const { return bytes_; }
    std::size_t column() const { return column_; }

    void build() {
        if (rows_.empty()) return;
        dimensions_ = vector_at(0).size();
        partition(0, rows_.size(), 0);
        const std::size_t n = rows_.size();
        // Row major: one row's coordinates are contiguous, which is what makes
        // the fused sweep read the arena as a single sequential stream.
        coords_.resize(n * dimensions_);
        ids_.resize(n);
        for (std::size_t row = 0; row < n; ++row) {
            const auto& vector = vector_at(row);
            std::memcpy(coords_.data() + row * dimensions_, vector.data(),
                        dimensions_ * sizeof(float));
            ids_[row] = std::get<std::int64_t>(rows_[row][primary_]);
        }
    }

    void query(const Vector& q, std::size_t limit, bool approximate, bool filtered,
               const Predicate& filter, const Visitor& visit) const {
        if (limit == 0 || rows_.empty()) return;
        std::vector<double> query(dimensions_);
        for (std::size_t d = 0; d < dimensions_; ++d) query[d] = q[d];
        std::priority_queue<Candidate> best;
        if (approximate) {
            search(0, rows_.size(), 0, query.data(), limit, 1.01, filter, best);
        } else {
            exact_scan(q.data(), query.data(), limit, filtered, filter, best);
        }
        std::vector<Candidate> ordered;
        ordered.reserve(best.size());
        while (!best.empty()) {
            ordered.push_back(best.top());
            best.pop();
        }
        for (auto i = ordered.rbegin(); i != ordered.rend(); ++i) {
            if (!visit(Row(rows_[i->row]))) break;
        }
    }

private:
    static constexpr std::size_t leaf = 24;

    struct Candidate {
        double distance;
        std::int64_t id;
        std::size_t row;
        bool operator<(const Candidate& other) const {
            return std::tie(distance, id) < std::tie(other.distance, other.id);
        }
    };

    // Prefilter survivor: float32 squared distance plus the tie-break key.
    struct Prefilter {
        float squared;
        std::int64_t id;
        std::uint32_t row;
        bool operator<(const Prefilter& other) const {
            if (squared != other.squared) return squared < other.squared;
            return id < other.id;
        }
    };

    const Vector& vector_at(std::size_t row) const { return std::get<Vector>(rows_[row][column_]); }

    // Bit-for-bit the same summation the SQL evaluator performs: ascending
    // dimension order, one double subtraction and one multiply-add per term.
    double distance_of(const Vector& vector, const double* q) const {
        double squared = 0;
        for (std::size_t d = 0; d < vector.size(); ++d) {
            const double delta = static_cast<double>(vector[d]) - q[d];
            squared += delta * delta;
        }
        return std::sqrt(squared);
    }

    static void offer(const Candidate& candidate, std::size_t limit,
                      std::priority_queue<Candidate>& best) {
        if (best.size() < limit) {
            best.push(candidate);
        } else if (candidate < best.top()) {
            best.pop();
            best.push(candidate);
        }
    }

    static std::size_t candidate_capacity(std::size_t limit) {
        const std::size_t scaled = limit * 8;
        return scaled < 64 ? 64 : scaled;
    }

    // Keeps the buffer bounded: compact to `keep` best entries and expose the
    // resulting threshold. nth_element only guarantees "before <= pivot", so the
    // threshold is the real maximum of the survivors; a too-small threshold would
    // silently drop rows that belong in the answer.
    static void compact(std::vector<Prefilter>& buffer, std::size_t keep, float& threshold) {
        std::nth_element(buffer.begin(), buffer.begin() + static_cast<std::ptrdiff_t>(keep),
                         buffer.end());
        buffer.resize(keep);
        threshold = std::max_element(buffer.begin(), buffer.end())->squared;
    }

    static void push(const Prefilter& candidate, std::size_t capacity,
                     std::vector<Prefilter>& buffer, float& threshold) {
        if (!(candidate.squared <= threshold)) return;
        buffer.push_back(candidate);
        if (buffer.size() >= capacity * 2) compact(buffer, capacity, threshold);
    }

    static float scalar_squared(const float* row, const float* q, std::size_t dims) {
        float total = 0;
        for (std::size_t d = 0; d < dims; ++d) {
            const float delta = row[d] - q[d];
            total += delta * delta;
        }
        return total;
    }

    void refine(const std::vector<Prefilter>& buffer, const double* q, std::size_t limit,
                std::priority_queue<Candidate>& best) const {
        for (const auto& item : buffer) {
            const auto row = static_cast<std::size_t>(item.row);
            offer({distance_of(vector_at(row), q), item.id, row}, limit, best);
        }
    }

    void exact_scan(const float* qf, const double* qd, std::size_t limit, bool filtered,
                    const Predicate& filter, std::priority_queue<Candidate>& best) const {
        const std::size_t total = rows_.size();
        const std::size_t dims = dimensions_;
        const std::size_t capacity = candidate_capacity(limit);
        std::vector<Prefilter> buffer;
        buffer.reserve(capacity * 2);
        float threshold = std::numeric_limits<float>::infinity();
        const float* arena = coords_.data();

#if MVD_X86
        if (have_avx2()) {
            if (filtered) {
                for (std::size_t row = 0; row < total; ++row) {
                    if (!filter(rows_[row])) continue;
                    push(Prefilter{single_row(qf, arena + row * dims, dims), ids_[row],
                                   static_cast<std::uint32_t>(row)},
                         capacity, buffer, threshold);
                }
            } else {
                sweep(qf, capacity, buffer, threshold);
            }
            refine(buffer, qd, limit, best);
            return;
        }
#endif
        for (std::size_t row = 0; row < total; ++row) {
            if (filtered && !filter(rows_[row])) continue;
            push(Prefilter{scalar_squared(arena + row * dims, qf, dims), ids_[row],
                           static_cast<std::uint32_t>(row)},
                 capacity, buffer, threshold);
        }
        refine(buffer, qd, limit, best);
    }

#if MVD_X86
    static bool have_avx2() {
        static const bool enabled = __builtin_cpu_supports("avx2");
        return enabled;
    }

    __attribute__((target("avx2,fma"), always_inline))
    static inline float reduce(__m256 value) {
        __m128 lo = _mm256_castps256_ps128(value);
        __m128 hi = _mm256_extractf128_ps(value, 1);
        __m128 sum = _mm_add_ps(lo, hi);
        sum = _mm_hadd_ps(sum, sum);
        sum = _mm_hadd_ps(sum, sum);
        return _mm_cvtss_f32(sum);
    }

    // One row, four independent accumulators so FMA latency is hidden.
    __attribute__((target("avx2,fma")))
    static float single_row(const float* q, const float* row, std::size_t dims) {
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        std::size_t d = 0;
        for (; d + 32 <= dims; d += 32) {
            const __m256 q0 = _mm256_loadu_ps(q + d);
            const __m256 q1 = _mm256_loadu_ps(q + d + 8);
            const __m256 q2 = _mm256_loadu_ps(q + d + 16);
            const __m256 q3 = _mm256_loadu_ps(q + d + 24);
            const __m256 v0 = _mm256_sub_ps(_mm256_loadu_ps(row + d), q0);
            const __m256 v1 = _mm256_sub_ps(_mm256_loadu_ps(row + d + 8), q1);
            const __m256 v2 = _mm256_sub_ps(_mm256_loadu_ps(row + d + 16), q2);
            const __m256 v3 = _mm256_sub_ps(_mm256_loadu_ps(row + d + 24), q3);
            a0 = _mm256_fmadd_ps(v0, v0, a0);
            a1 = _mm256_fmadd_ps(v1, v1, a1);
            a2 = _mm256_fmadd_ps(v2, v2, a2);
            a3 = _mm256_fmadd_ps(v3, v3, a3);
        }
        for (; d + 8 <= dims; d += 8) {
            const __m256 v = _mm256_sub_ps(_mm256_loadu_ps(row + d), _mm256_loadu_ps(q + d));
            a0 = _mm256_fmadd_ps(v, v, a0);
        }
        float total = reduce(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        for (; d < dims; ++d) {
            const float delta = row[d] - q[d];
            total += delta * delta;
        }
        return total;
    }

    // Four rows per step with eight independent accumulator chains: 64 FMAs per
    // step at two per cycle, so the loop runs at throughput instead of at FMA
    // latency. Everything stays inside this function so the compiler can inline
    // the helper intrinsics.
    __attribute__((target("avx2,fma")))
    void sweep(const float* q, std::size_t capacity, std::vector<Prefilter>& buffer,
               float& threshold) const {
        const std::size_t total = rows_.size();
        const std::size_t dims = dimensions_;
        const float* arena = coords_.data();
        std::size_t row = 0;
        for (; row + 4 <= total; row += 4) {
            const float* p0 = arena + (row + 0) * dims;
            const float* p1 = arena + (row + 1) * dims;
            const float* p2 = arena + (row + 2) * dims;
            const float* p3 = arena + (row + 3) * dims;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
            __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
            __m256 d0 = _mm256_setzero_ps(), d1 = _mm256_setzero_ps();
            std::size_t d = 0;
            for (; d + 16 <= dims; d += 16) {
                const __m256 q0 = _mm256_loadu_ps(q + d);
                const __m256 q1 = _mm256_loadu_ps(q + d + 8);
                const __m256 va = _mm256_sub_ps(_mm256_loadu_ps(p0 + d), q0);
                const __m256 vb = _mm256_sub_ps(_mm256_loadu_ps(p0 + d + 8), q1);
                a0 = _mm256_fmadd_ps(va, va, a0);
                a1 = _mm256_fmadd_ps(vb, vb, a1);
                const __m256 vc = _mm256_sub_ps(_mm256_loadu_ps(p1 + d), q0);
                const __m256 vd = _mm256_sub_ps(_mm256_loadu_ps(p1 + d + 8), q1);
                b0 = _mm256_fmadd_ps(vc, vc, b0);
                b1 = _mm256_fmadd_ps(vd, vd, b1);
                const __m256 ve = _mm256_sub_ps(_mm256_loadu_ps(p2 + d), q0);
                const __m256 vf = _mm256_sub_ps(_mm256_loadu_ps(p2 + d + 8), q1);
                c0 = _mm256_fmadd_ps(ve, ve, c0);
                c1 = _mm256_fmadd_ps(vf, vf, c1);
                const __m256 vg = _mm256_sub_ps(_mm256_loadu_ps(p3 + d), q0);
                const __m256 vh = _mm256_sub_ps(_mm256_loadu_ps(p3 + d + 8), q1);
                d0 = _mm256_fmadd_ps(vg, vg, d0);
                d1 = _mm256_fmadd_ps(vh, vh, d1);
            }
            float s0 = reduce(_mm256_add_ps(a0, a1));
            float s1 = reduce(_mm256_add_ps(b0, b1));
            float s2 = reduce(_mm256_add_ps(c0, c1));
            float s3 = reduce(_mm256_add_ps(d0, d1));
            for (; d < dims; ++d) {
                const float qd = q[d];
                const float t0 = p0[d] - qd; s0 += t0 * t0;
                const float t1 = p1[d] - qd; s1 += t1 * t1;
                const float t2 = p2[d] - qd; s2 += t2 * t2;
                const float t3 = p3[d] - qd; s3 += t3 * t3;
            }
            if (s0 <= threshold)
                buffer.push_back(Prefilter{s0, ids_[row + 0], static_cast<std::uint32_t>(row + 0)});
            if (s1 <= threshold)
                buffer.push_back(Prefilter{s1, ids_[row + 1], static_cast<std::uint32_t>(row + 1)});
            if (s2 <= threshold)
                buffer.push_back(Prefilter{s2, ids_[row + 2], static_cast<std::uint32_t>(row + 2)});
            if (s3 <= threshold)
                buffer.push_back(Prefilter{s3, ids_[row + 3], static_cast<std::uint32_t>(row + 3)});
            if (buffer.size() >= capacity * 2) compact(buffer, capacity, threshold);
        }
        for (; row < total; ++row) {
            const float s = single_row(q, arena + row * dims, dims);
            if (!(s <= threshold)) continue;
            buffer.push_back(Prefilter{s, ids_[row], static_cast<std::uint32_t>(row)});
            if (buffer.size() >= capacity * 2) compact(buffer, capacity, threshold);
        }
    }
#endif

    void partition(std::size_t lo, std::size_t hi, std::size_t axis) {
        if (hi - lo <= leaf) return;
        const auto mid = lo + (hi - lo) / 2;
        std::nth_element(rows_.begin() + lo, rows_.begin() + mid, rows_.begin() + hi,
                         [&](const Row& a, const Row& b) {
            const auto x = std::get<Vector>(a[column_])[axis];
            const auto y = std::get<Vector>(b[column_])[axis];
            if (x != y) return x < y;
            return std::get<std::int64_t>(a[primary_]) < std::get<std::int64_t>(b[primary_]);
        });
        const auto next = (axis + 1) % dimensions_;
        partition(lo, mid, next);
        partition(mid + 1, hi, next);
    }

    void consider(std::size_t row, const double* q, std::size_t limit, const Predicate& filter,
                  std::priority_queue<Candidate>& best) const {
        if (!filter(rows_[row])) return;
        offer({distance_of(vector_at(row), q), ids_[row], row}, limit, best);
    }

    void search(std::size_t lo, std::size_t hi, std::size_t axis, const double* q, std::size_t limit,
                double ratio, const Predicate& filter, std::priority_queue<Candidate>& best) const {
        if (hi - lo <= leaf) {
            for (auto row = lo; row < hi; ++row) consider(row, q, limit, filter, best);
            return;
        }
        const auto mid = lo + (hi - lo) / 2;
        consider(mid, q, limit, filter, best);
        const double delta = q[axis] - static_cast<double>(vector_at(mid)[axis]);
        const auto next = (axis + 1) % dimensions_;
        const bool left_first = delta < 0;
        if (left_first) search(lo, mid, next, q, limit, ratio, filter, best);
        else search(mid + 1, hi, next, q, limit, ratio, filter, best);

        // Explore both sides until K eligible rows are known. Leave a rounding
        // margin at the cutoff and keep equal-distance ties on the boundary.
        if (best.size() < limit || std::abs(delta) * ratio <=
            std::nextafter(best.top().distance, std::numeric_limits<double>::infinity())) {
            if (left_first) search(mid + 1, hi, next, q, limit, ratio, filter, best);
            else search(lo, mid, next, q, limit, ratio, filter, best);
        }
    }

    std::size_t column_;
    std::size_t primary_;
    std::size_t dimensions_ = 0;
    std::size_t bytes_ = 0;
    std::vector<Row> rows_;
    std::vector<float> coords_;
    std::vector<std::int64_t> ids_;
};

} // namespace mvd