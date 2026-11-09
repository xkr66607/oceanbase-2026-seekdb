#pragma once

#include "db.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <queue>
#include <tuple>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#define MVD_X86 1
#include <immintrin.h>
#else
#define MVD_X86 0
#endif

namespace mvd {

// Disposable snapshot of committed rows; the journal remains the source of truth.
//
// Exact queries sweep the snapshot dimension by dimension: each group of eight
// dimensions updates the running sum of every row in place, so the arena is read
// as short sequential streams while every row still receives its terms in
// dimension order (0..n-1, one double add per term), exactly like the SQL
// expression evaluator. Index selection and SQL ordering therefore observe
// bit-identical distances, which is what makes ties and almost-ties resolve by
// primary key on both paths. Filtered queries only walk the rows that pass the
// predicate.
//
// Approximate queries keep the median-partitioned depth-first search; its
// distances use the same row-ordered summation as the SQL evaluator.
class VectorIndex {
public:
    VectorIndex(std::size_t column, std::size_t primary) : column_(column), primary_(primary) {}

    bool add(Row&& row, std::size_t budget) {
        std::size_t bytes = sizeof(Row) + row.capacity() * sizeof(Value);
        for (const auto& v : row) {
            if (auto* text = std::get_if<std::string>(&v)) bytes += text->capacity() + 1;
            if (auto* vec = std::get_if<Vector>(&v)) bytes += vec->capacity() * sizeof(float);
        }
        // Account for unused capacity when the outer vector grows, and for the
        // flat coordinate arena, the primary-key mirror and the running-sum
        // accumulator used by dense exact scans.
        bytes += sizeof(Row);
        const auto& vector = std::get<Vector>(row[column_]);
        bytes += vector.size() * sizeof(float) + sizeof(std::int64_t) + sizeof(double);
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
        coords_.assign(n * dimensions_, 0.0f);
        accumulator_.assign(n, 0.0);
        ids_.resize(n);
        for (std::size_t row = 0; row < n; ++row) {
            const auto& vector = vector_at(row);
            for (std::size_t d = 0; d < dimensions_; ++d) coords_[d * n + row] = vector[d];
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
            exact_scan(query.data(), limit, filtered, filter, best);
        }
        std::vector<Candidate> ordered;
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

    // Dense scans read the dimension-major arena in row blocks. A filtered scan
    // only touches the rows that pass the predicate, so it walks the compact
    // row vectors instead of reading the whole arena.
    void exact_scan(const double* q, std::size_t limit, bool filtered, const Predicate& filter,
                    std::priority_queue<Candidate>& best) const {
#if MVD_X86
        if (!filtered && have_avx2()) {
            exact_scan_sweep(q, limit, best);
            return;
        }
#endif
        for (std::size_t row = 0; row < rows_.size(); ++row) {
            if (filtered && !filter(rows_[row])) continue;
            offer({distance_of(vector_at(row), q), ids_[row], row}, limit, best);
        }
    }

#if MVD_X86
    static bool have_avx2() {
        static const bool enabled = __builtin_cpu_supports("avx2");
        return enabled;
    }

    // Dimension-major sweep: for each group of eight dimensions the running sum
    // of every row is updated in place, so the arena is read as a sequence of
    // short sequential streams and a row's terms still arrive in ascending
    // dimension order. Each lane holds one row, four rows per vector, so no
    // arithmetic reassociation happens and every sum equals distance_of().
    __attribute__((target("avx2")))
    void exact_scan_sweep(const double* q, std::size_t limit,
                          std::priority_queue<Candidate>& best) const {
        const std::size_t total = rows_.size();
        const std::size_t dimensions = dimensions_;
        const float* arena = coords_.data();
        double* acc = accumulator_.data();
        for (std::size_t row = 0; row < total; ++row) acc[row] = 0.0;
        std::size_t d = 0;
        for (; d + 8 <= dimensions; d += 8) {
            const __m256d q0 = _mm256_set1_pd(q[d]);
            const __m256d q1 = _mm256_set1_pd(q[d + 1]);
            const __m256d q2 = _mm256_set1_pd(q[d + 2]);
            const __m256d q3 = _mm256_set1_pd(q[d + 3]);
            const __m256d q4 = _mm256_set1_pd(q[d + 4]);
            const __m256d q5 = _mm256_set1_pd(q[d + 5]);
            const __m256d q6 = _mm256_set1_pd(q[d + 6]);
            const __m256d q7 = _mm256_set1_pd(q[d + 7]);
            std::size_t row = 0;
            for (; row + 4 <= total; row += 4) {
                const float* base = arena + d * total + row;
                __m256d s = _mm256_loadu_pd(acc + row);
#define MVD_TERM(k, qk) do { \
                const __m256d x = \
                    _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(base + (k) * total)), qk); \
                s = _mm256_add_pd(s, _mm256_mul_pd(x, x)); \
            } while (0)
                MVD_TERM(0, q0);
                MVD_TERM(1, q1);
                MVD_TERM(2, q2);
                MVD_TERM(3, q3);
                MVD_TERM(4, q4);
                MVD_TERM(5, q5);
                MVD_TERM(6, q6);
                MVD_TERM(7, q7);
#undef MVD_TERM
                _mm256_storeu_pd(acc + row, s);
            }
            for (; row < total; ++row) {
                double s = acc[row];
                for (std::size_t k = 0; k < 8; ++k) {
                    const double delta =
                        static_cast<double>(arena[(d + k) * total + row]) - q[d + k];
                    s += delta * delta;
                }
                acc[row] = s;
            }
        }
        for (; d < dimensions; ++d) {
            const __m256d qd = _mm256_set1_pd(q[d]);
            const float* base = arena + d * total;
            std::size_t row = 0;
            for (; row + 4 <= total; row += 4) {
                __m256d s = _mm256_loadu_pd(acc + row);
                const __m256d x =
                    _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(base + row)), qd);
                s = _mm256_add_pd(s, _mm256_mul_pd(x, x));
                _mm256_storeu_pd(acc + row, s);
            }
            for (; row < total; ++row) {
                const double delta = static_cast<double>(base[row]) - q[d];
                acc[row] += delta * delta;
            }
        }
        for (std::size_t row = 0; row < total; ++row) {
            offer({std::sqrt(acc[row]), ids_[row], row}, limit, best);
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
    // Per-query running sums of the dense sweep, one double per row.
    mutable std::vector<double> accumulator_;
};

} // namespace mvd