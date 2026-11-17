#pragma once

#include "db.hpp"
#include "half.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <queue>
#include <string_view>
#include <tuple>
#include <unordered_map>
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
// are re-scored with the scalar double summation the SQL evaluator uses. If
// the float32 cutoff cannot rule out discarded rows, scan in double instead.
//
// Approximate queries keep the median-partitioned depth-first search.
class VectorIndex {
public:
    VectorIndex(std::size_t column, std::size_t primary, std::shared_ptr<const char> mapping = {})
        : column_(column), primary_(primary), mapping_(std::move(mapping)) {}

    static bool compact_snapshot_enabled() { return compact_enabled(); }

    bool add(Row&& row, std::size_t budget) {
        budget_ = budget;
        const auto* vector = std::get_if<Vector>(&row[column_]);
        // The index loader may supply the vector column already in the
        // snapshot's byte format when it comes from a half journal record.
        const auto dimension = vector ? vector->size() : encoded_dimensions(encoded_vector(row[column_]));
        // Compress before retaining the row: never keep a full float32 snapshot
        // alongside a second complete arena, which would raise peak memory.
        if (vector && compact_enabled()) {
            std::string encoded;
            const auto& v = *vector;
            bool fits = true;
            for (float x : v) {
                std::uint16_t bits = 0;
                if (!encode_half(x, bits)) { fits = false; break; }
            }
            if (fits) {
                encoded.resize(dimension * 2);
                for (std::size_t i = 0; i < dimension; ++i) {
                    std::uint16_t bits = 0;
                    encode_half(v[i], bits);
                    encoded[i * 2] = static_cast<char>(bits & 255);
                    encoded[i * 2 + 1] = static_cast<char>(bits >> 8);
                }
                row[column_] = std::move(encoded);
            }
        }
        std::size_t bytes = sizeof(Row) + row.capacity() * sizeof(Value);
        for (const auto& v : row) {
            if (auto* text = std::get_if<std::string>(&v)) bytes += text->capacity() + 1;
            if (auto* vec = std::get_if<Vector>(&v)) bytes += vec->capacity() * sizeof(float);
        }
        // Reserve space for growing row and equality-position arrays, plus
        // the small equality map and the decode scratch vectors.
        bytes += sizeof(Row) + 2 * sizeof(std::uint32_t);
        if (rows_.empty()) bytes += equality_map_budget + ((row.size() + 63) / 64) * 8
            + std::max<std::size_t>(4096, dimension * sizeof(float) * 4);
        bytes += dimension * sizeof(float) + sizeof(std::int64_t);
        if (bytes > budget - bytes_) return false;
        bytes_ += bytes;
        rows_.push_back(std::move(row));
        return true;
    }

    std::size_t bytes() const { return bytes_; }
    std::size_t column() const { return column_; }

    bool deferred_text() const { return deferred_text_; }

    void build(bool deferred_text) {
        deferred_text_ = deferred_text;
        if (rows_.empty()) return;
        dimensions_ = vector_at(0).size();
        partition(0, rows_.size(), 0);
        const std::size_t n = rows_.size();
        // Row major: one row's coordinates are contiguous, which is what makes
        // the fused sweep read the arena as a single sequential stream.
        ids_.resize(n);
        for (std::size_t row = 0; row < n; ++row)
            ids_[row] = std::get<std::int64_t>(rows_[row][primary_]);
        if (build_equal_vectors()) return;
        if (build_geometry_blocks()) return;
#if MVD_X86
        if (have_avx2() && dimensions_ >= 32 && dimensions_ <= 1024 && dimensions_ % 32 == 0) {
            double max_value = 0;
            for (std::size_t row = 0; row < n; ++row)
                for (float value : vector_at(row))
                    max_value = std::max(max_value, std::abs(static_cast<double>(value)));
            if (max_value > 0) {
                packed_step_ = max_value / 127.0;
                const bool vnni = have_vnni();
                const int row_bias = vnni ? 128 : 64;
                const int norm_units = vnni ? 1 : 4;
                const double row_step = vnni ? packed_step_ : packed_step_ * 2;
                const double inverse_step = 1.0 / row_step;
                packed_.resize(n * dimensions_);
                packed_norm_.resize(n);
                // Worst per-row norm of the quantisation residual, in real units.
                // The reverse-triangle bound on a quantised distance needs an
                // error term that covers both the row and the query residual;
                // the textbook worst case is half a step per dimension, i.e.
                // sqrt(dims)/2 steps for each side, but the actual residual is
                // much smaller and this is what makes it usable.
                double worst_residual = 0;
                for (std::size_t row = 0; row < n; ++row) {
                    const auto& vector = vector_at(row);
                    int norm = 0;
                    double residual = 0;
                    for (std::size_t d = 0; d < dimensions_; ++d) {
                        // The scale keeps rounded codes within [-127, 127].
                        // Measure the residual against the code actually stored.
                        const double scaled = vector[d] * inverse_step;
                        const auto code = static_cast<std::int8_t>(scaled + std::copysign(0.5, scaled));
                        // AVX2 row codes are in [-64,64] at twice the query
                        // step. Adding 64 keeps every pair product at most
                        // 2 * 128 * 127 in magnitude, below int16 saturation.
                        const int biased = static_cast<int>(code) + row_bias;
                        packed_[row * dimensions_ + d] = static_cast<std::int8_t>(
                            biased < 128 ? biased : biased - 256);
                        norm += code * code;
                        const double delta = static_cast<double>(vector[d])
                            - static_cast<double>(code) * row_step;
                        residual += delta * delta;
                    }
                    packed_norm_[row] = norm * norm_units;
                    worst_residual = std::max(worst_residual, residual);
                }
                // Round the norm up so the float store can only over-estimate.
                packed_residual_ = std::nextafter(
                    static_cast<float>(std::sqrt(worst_residual)),
                    std::numeric_limits<float>::infinity());
                build_blocks();
                return;
            }
        }
#endif
        coords_.resize(n * dimensions_);
        for (std::size_t row = 0; row < n; ++row)
            std::memcpy(coords_.data() + row * dimensions_, vector_at(row).data(),
                        dimensions_ * sizeof(float));
        build_blocks();
    }

    void query(const Vector& q, std::size_t limit, bool approximate, bool filtered,
               bool materialize_vector, const Predicate& filter, const IndexVisitor& visit,
               const std::optional<ScalarEquality>& equality) const {
        if (limit == 0 || rows_.empty()) return;
        std::vector<double> query(dimensions_);
        for (std::size_t d = 0; d < dimensions_; ++d) query[d] = q[d];
        std::priority_queue<Candidate> best;
        if (approximate) {
            search(0, rows_.size(), 0, query.data(), limit, 1.01, filter, best);
        } else if (!equal_vectors_.empty()) {
            grouped_exact(query.data(), limit, filtered, filter, best, equality);
        } else if (!geometry_rows_.empty()) {
            geometry_exact(query.data(), limit, filtered, filter, best, equality);
        } else if (!filtered && !blocks_.empty()) {
            block_exact(query.data(), limit, best);
        } else {
            exact_scan(q.data(), query.data(), limit, filtered, filter, best, equality);
        }
        std::vector<Candidate> ordered;
        ordered.reserve(best.size());
        while (!best.empty()) {
            ordered.push_back(best.top());
            best.pop();
        }
        Row materialized;
        for (auto i = ordered.rbegin(); i != ordered.rend(); ++i) {
            const auto& row = rows_[i->row];
            // When the projection only needs the supplied distance, leave
            // the vector encoded. The visitor won't inspect that column.
            if (!materialize_vector || std::holds_alternative<Vector>(row[column_])) {
                if (!visit(row, i->distance)) break;
            } else {
                if (materialized.empty()) {
                    materialized.resize(row.size());
                    materialized[column_] = Vector{};
                }
                for (std::size_t c = 0; c < row.size(); ++c)
                    if (c != column_) materialized[c] = row[c];
                std::get<Vector>(materialized[column_]) = vector_at(i->row);
                if (!visit(materialized, i->distance)) break;
            }
        }
    }

private:
    struct Candidate;
    static constexpr std::size_t block_size = 64;
    static constexpr std::size_t equality_max_keys = 32;
    static constexpr std::size_t equality_map_budget = 4096;
    struct Block {
        std::size_t begin, end;
        std::int64_t min_id;
        bool constant;
    };

    bool build_equal_vectors() {
        // A bounded probe gives common duplicated embeddings an exact path
        // with one distance per distinct coordinate array. High-cardinality
        // data retains the packed scan and pays only for the small probe.
        if (rows_.size() < 128) return false;
        const auto max_groups = std::min<std::size_t>(256, rows_.size() / 32);
        const auto charge = rows_.size() * 2 * sizeof(std::uint32_t) + max_groups * 128 + 4096;
        if (charge > budget_ - bytes_) return false;
        try {
            std::unordered_map<std::string_view, std::size_t> by_value;
            by_value.reserve(max_groups);
            std::vector<std::vector<std::uint32_t>> groups;
            groups.reserve(max_groups);
            for (std::size_t row = 0; row < rows_.size(); ++row) {
                const auto& val = rows_[row][column_];
                const auto* raw = std::get_if<Vector>(&val);
                const auto key = raw
                    ? std::string_view(reinterpret_cast<const char*>(raw->data()), raw->size() * sizeof(float))
                    : encoded_vector(val).bytes;
                const auto [entry, inserted] = by_value.try_emplace(key, groups.size());
                if (inserted) {
                    if (groups.size() == max_groups) return false;
                    groups.emplace_back();
                }
                groups[entry->second].push_back(static_cast<std::uint32_t>(row));
            }
            for (auto& group : groups) {
                std::sort(group.begin(), group.end(), [this](auto a, auto b) { return ids_[a] < ids_[b]; });
            }
            equal_vectors_ = std::move(groups);
            bytes_ += charge;
        } catch (const std::bad_alloc&) {
            return false;
        }
        return true;
    }

    void clear_blocks() {
        std::vector<Block>().swap(blocks_);
        std::vector<float>().swap(box_min_);
        std::vector<float>().swap(box_max_);
    }

    bool build_geometry_blocks() {
        const auto n = rows_.size();
        if (n < 1024 || dimensions_ < 16 || dimensions_ > 2048
            || std::getenv("MVD_DISABLE_BLOCK_BOUNDS")) return false;
        constexpr std::size_t axes = 4;
        constexpr std::size_t bins = 8;
        constexpr std::size_t bucket_count = bins * bins * bins * bins;
        constexpr std::size_t sample_size = 512;
        const auto group_limit = std::min<std::size_t>(256, n / 16);
        const auto charge = n * sizeof(std::uint32_t);
        const auto scratch_charge = 2 * charge + group_limit * 64 + bucket_count * sizeof(int);
        if (bytes_ > budget_ || charge + scratch_charge > budget_ - bytes_) return false;

        // Probe a small, spread-out sample to choose membership. Every
        // accepted block computes its bounds from all of its stored rows.
        std::array<double, axes> low, high;
        low.fill(std::numeric_limits<double>::infinity());
        high.fill(-std::numeric_limits<double>::infinity());
        for (std::size_t i = 0; i < sample_size; ++i) {
            const auto& row = rows_[i * n / sample_size];
            for (std::size_t a = 0; a < axes; ++a) {
                const auto value = static_cast<double>(coordinate(row, a));
                low[a] = std::min(low[a], value);
                high[a] = std::max(high[a], value);
            }
        }
        std::array<double, axes> inverse{};
        for (std::size_t a = 0; a < axes; ++a)
            if (low[a] < high[a]) inverse[a] = bins / (high[a] - low[a]);
        const auto bucket = [&](const Row& row) {
            std::size_t key = 0;
            for (std::size_t a = 0; a < axes; ++a) {
                const auto scaled = (static_cast<double>(coordinate(row, a)) - low[a]) * inverse[a];
                key = key * bins + static_cast<std::size_t>(std::clamp(scaled, 0.0, double(bins - 1)));
            }
            return key;
        };
        std::array<int, bucket_count> group_ids;
        group_ids.fill(-1);
        std::size_t distinct = 0;
        for (std::size_t i = 0; i < sample_size; ++i) {
            auto& slot = group_ids[bucket(rows_[i * n / sample_size])];
            if (slot >= 0) continue;
            slot = 0;
            if (++distinct > std::min(group_limit, sample_size / 4)) return false;
        }
        if (distinct < 4) return false;

        try {
            std::vector<std::size_t> ends;
            {
                group_ids.fill(-1);
                std::vector<std::vector<std::uint32_t>> groups;
                groups.reserve(group_limit);
                for (std::size_t row = 0; row < n; ++row) {
                    auto& slot = group_ids[bucket(rows_[row])];
                    if (slot < 0) {
                        if (groups.size() == group_limit) return false;
                        slot = static_cast<int>(groups.size());
                        groups.emplace_back();
                    }
                    auto& group = groups[static_cast<std::size_t>(slot)];
                    if (group.size() == n / 8) return false;
                    group.push_back(static_cast<std::uint32_t>(row));
                }
                ends.reserve(groups.size());
                geometry_rows_.reserve(n);
                for (const auto& group : groups) {
                    geometry_rows_.insert(geometry_rows_.end(), group.begin(), group.end());
                    ends.push_back(geometry_rows_.size());
                }
            }
            bytes_ += charge;
            if (build_blocks(ends)) return true;
            bytes_ -= charge;
        } catch (const std::bad_alloc&) {
            // Keep the original packed scan when construction runs out of room.
        }
        std::vector<std::uint32_t>().swap(geometry_rows_);
        return false;
    }

    std::size_t block_row(std::size_t offset) const {
        return geometry_rows_.empty() ? offset : geometry_rows_[offset];
    }

    bool build_blocks(const std::vector<std::size_t>& ends = {}) {
        if (rows_.size() < 128 || dimensions_ > 2048
            || std::getenv("MVD_DISABLE_BLOCK_BOUNDS")) return false;
        const auto count = ends.empty() ? (rows_.size() + block_size - 1) / block_size : ends.size();
        // Charge both bounds, exact vector capacities, and construction/query
        // bookkeeping with slack. Insufficient room keeps the original path.
        const auto charge = count * (2 * dimensions_ * sizeof(float)
                                     + sizeof(Block) + 64)
                            + 2 * dimensions_ * sizeof(float) + 4096;
        if (bytes_ > budget_ || charge > budget_ - bytes_) return false;
        try {
            blocks_.reserve(count);
            box_min_.assign(count * dimensions_, std::numeric_limits<float>::infinity());
            box_max_.assign(count * dimensions_, -std::numeric_limits<float>::infinity());
            Vector global_min(dimensions_, std::numeric_limits<float>::infinity());
            Vector global_max(dimensions_, -std::numeric_limits<float>::infinity());
            double local_span = 0, global_span = 0;
            std::size_t begin = 0;
            for (std::size_t b = 0; b < count; ++b) {
                const auto end = ends.empty() ? std::min(begin + block_size, rows_.size()) : ends[b];
                auto* lo = box_min_.data() + b * dimensions_;
                auto* hi = box_max_.data() + b * dimensions_;
                auto id = std::numeric_limits<std::int64_t>::max();
                for (auto offset = begin; offset < end; ++offset) {
                    const auto row = block_row(offset);
                    const auto& values = vector_at(row);
                    id = std::min(id, ids_[row]);
                    for (std::size_t d = 0; d < dimensions_; ++d) {
                        lo[d] = std::min(lo[d], values[d]);
                        hi[d] = std::max(hi[d], values[d]);
                    }
                }
                bool constant = true;
                for (std::size_t d = 0; d < dimensions_; ++d) {
                    const double delta = static_cast<double>(hi[d]) - lo[d];
                    local_span += delta * delta;
                    constant = constant && lo[d] == hi[d];
                    global_min[d] = std::min(global_min[d], lo[d]);
                    global_max[d] = std::max(global_max[d], hi[d]);
                }
                blocks_.push_back({begin, end, id, constant});
                begin = end;
            }
            for (std::size_t d = 0; d < dimensions_; ++d) {
                const double delta = static_cast<double>(global_max[d]) - global_min[d];
                global_span += delta * delta;
            }
            // Broad random blocks provide weak bounds. Pay no query-time
            // bounding cost when the observed geometry offers little pruning.
            const double span_fraction = ends.empty() ? .20 : .02;
            if (global_span > 0 && local_span > span_fraction * count * global_span) {
                clear_blocks();
                return false;
            }
            bytes_ += charge;
            return true;
        } catch (const std::bad_alloc&) {
            clear_blocks();
            return false;
        }
    }

    void block_exact(const double* q, std::size_t limit, std::priority_queue<Candidate>& best,
                     const std::vector<std::uint32_t>* positions = nullptr,
                     const Predicate* filter = nullptr) const {
        struct Bound { double distance; std::int64_t id; std::size_t block; };
        std::vector<Bound> order;
        order.reserve(blocks_.size());
        // The closest coordinate in the box has no greater absolute delta
        // than any member. Monotone rounding of the squares and sum in SQL
        // dimension order preserves the lower bound through sqrt.
        for (std::size_t b = 0; b < blocks_.size(); ++b) {
            const auto* lo = box_min_.data() + b * dimensions_;
            const auto* hi = box_max_.data() + b * dimensions_;
            double squared = 0;
            for (std::size_t d = 0; d < dimensions_; ++d) {
                const double nearest = std::max(static_cast<double>(lo[d]),
                                               std::min(q[d], static_cast<double>(hi[d])));
                const double delta = nearest - q[d];
                squared += delta * delta;
            }
            order.push_back({std::sqrt(squared), blocks_[b].min_id, b});
        }
        std::sort(order.begin(), order.end(), [](const Bound& a, const Bound& b) {
            return std::tie(a.distance, a.id) < std::tie(b.distance, b.id);
        });
        for (const auto& bound : order) {
            if (best.size() == limit && (bound.distance > best.top().distance
                || (bound.distance == best.top().distance && bound.id >= best.top().id))) break;
            const auto& block = blocks_[bound.block];
            const auto visit = [&](std::size_t row) {
                if (filter && !(*filter)(rows_[row])) return;
                const auto distance = block.constant ? bound.distance : distance_of(row, q);
                offer({distance, ids_[row], row}, limit, best);
            };
            if (positions) {
                auto row = std::lower_bound(positions->begin(), positions->end(), block.begin);
                for (; row != positions->end() && *row < block.end; ++row) visit(*row);
            } else {
                for (auto offset = block.begin; offset < block.end; ++offset) visit(block_row(offset));
            }
        }
    }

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
    //
    // Member order is chosen so the type is exactly 16 bytes: the repeated
    // nth_element pass copies elements around, and 16-byte copies are a third
    // cheaper than the 24-byte layout that a trailing int64 forced.
    struct Prefilter {
        float squared;
        std::uint32_t row;
        std::int64_t id;
        bool operator<(const Prefilter& other) const {
            if (squared != other.squared) return squared < other.squared;
            return id < other.id;
        }
        static Prefilter make(float squared, std::int64_t id, std::uint32_t row) {
            return Prefilter{squared, row, id};
        }
    };
    static_assert(sizeof(Prefilter) == 16, "prefilter survivor must stay 16 bytes");

    static bool compact_enabled() {
        static const bool value = std::getenv("MVD_DISABLE_COMPACT_INDEX") == nullptr;
        return value;
    }
#if MVD_X86
    __attribute__((target("avx,f16c")))
    static void decode_half_f16c(const char* data, float* values, std::size_t size) {
        std::size_t d = 0;
        for (; d + 8 <= size; d += 8) {
            const auto bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 2 * d));
            _mm256_storeu_ps(values + d, _mm256_cvtph_ps(bits));
        }
        for (; d < size; ++d) values[d] = decode_half(data + 2 * d);
    }
#endif
    static void decode_values(const char* data, float* values, std::size_t size) {
#if MVD_X86
        static const bool accelerated = __builtin_cpu_supports("avx")
            && __builtin_cpu_supports("f16c")
            && std::getenv("MVD_DISABLE_F16C_CODEC") == nullptr;
        if (accelerated) { decode_half_f16c(data, values, size); return; }
#endif
        for (std::size_t d = 0; d < size; ++d) values[d] = decode_half(data + 2 * d);
    }
    static JournalVector encoded_vector(const Value& value) {
        if (const auto* borrowed = std::get_if<JournalVector>(&value)) return *borrowed;
        return {std::get<std::string>(value), true};
    }

    static std::size_t encoded_dimensions(const JournalVector& vector) {
        return vector.bytes.size() / (vector.half ? 2 : sizeof(float));
    }

    float coordinate(const Row& row, std::size_t axis) const {
        if (const auto* v = std::get_if<Vector>(&row[column_])) return (*v)[axis];
        const auto encoded = encoded_vector(row[column_]);
        if (encoded.half) return decode_half(encoded.bytes.data() + axis * 2);
        float value;
        std::memcpy(&value, encoded.bytes.data() + axis * sizeof value, sizeof value);
        return value;
    }
    const Vector& vector_at(std::size_t row) const {
        if (const auto* v = std::get_if<Vector>(&rows_[row][column_])) return *v;
        const auto encoded = encoded_vector(rows_[row][column_]);
        // Four consecutive scan rows use distinct slots and retain valid data
        // throughout the four-row SIMD kernel.
        auto& decoded = scratch_[row % scratch_.size()];
        decoded.resize(encoded_dimensions(encoded));
        if (encoded.half) decode_values(encoded.bytes.data(), decoded.data(), decoded.size());
        else std::memcpy(decoded.data(), encoded.bytes.data(), encoded.bytes.size());
        return decoded;
    }

    const float* scan_coordinates(std::size_t row) const {
        return coords_.empty() ? vector_at(row).data() : coords_.data() + row * dimensions_;
    }

    // Bit-for-bit the same summation the SQL evaluator performs: ascending
    // dimension order, one double subtraction and one multiply-add per term.
    double distance_of(std::size_t row, const double* q) const {
#if MVD_X86
        if (dimensions_ >= 16 && have_avx2()) {
            const auto* mapped = std::get_if<JournalVector>(&rows_[row][column_]);
            if (mapped && !mapped->half) return distance_avx2(mapped->bytes.data(), q, dimensions_);
            return distance_avx2(reinterpret_cast<const char*>(vector_at(row).data()), q, dimensions_);
        }
#endif
        const auto& vector = vector_at(row);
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

    // How many survivors to retain per requested result. The retained window is
    // what licenses the exact answer: everything outside it must be provably
    // farther than the current k-th exact distance, so the window has to reach
    // past the k-th coded distance by the residual margin. Measuring the row and
    // query residuals instead of assuming half a step per dimension makes that
    // margin about three times tighter, which is why three per result now beats
    // the four that were needed before. Going to two gains a little more on
    // spread-out data but leaves less headroom when many coordinates quantise to
    // the same code, where the window has to clear a whole block of ties.
    static std::size_t candidate_capacity(std::size_t limit) {
        const std::size_t scaled = limit * 3;
        return scaled < 16 ? 16 : scaled;
    }

    // Retained-set cutoff. `squared` bounds every discarded row; `id` carries the
    // same tie-break the compaction uses, so a candidate that merely ties the
    // cutoff cannot keep re-entering the buffer.
    struct PrefilterCutoff {
        float squared = std::numeric_limits<float>::infinity();
        std::int64_t id = std::numeric_limits<std::int64_t>::max();
        bool discarded = false;
    };

    // True when the candidate can still displace something the window keeps.
    // Comparing only the distance admits every tie, and a table of identical or
    // heavily clustered vectors then re-fills the buffer and compacts once per
    // `capacity` rows for the whole scan: on 4000 identical rows that is a
    // hundred-odd O(capacity) partitions where a handful suffice. The id test
    // costs nothing on spread-out data because distances there rarely tie, and it
    // matches the ordering compact() itself keeps, so the retained set is
    // unchanged.
    static bool admits(const Prefilter& candidate, const PrefilterCutoff& cutoff) {
        if (candidate.squared > cutoff.squared) return false;
        if (candidate.squared < cutoff.squared) return true;
        // Inspect validity only on distance ties, preserving the usual fast path.
        // NaNs are rejected; (+infinity, INT64_MAX) is a real initial candidate.
        return candidate.squared == cutoff.squared
            && (!cutoff.discarded || candidate.id < cutoff.id);
    }

    // Every discarded approximate distance is at least the cutoff. Subsequent
    // compactions can only lower it.
    static void compact(std::vector<Prefilter>& buffer, std::size_t keep, PrefilterCutoff& cutoff) {
        const auto last_kept = buffer.begin() + static_cast<std::ptrdiff_t>(keep - 1);
        std::nth_element(buffer.begin(), last_kept, buffer.end());
        cutoff.squared = last_kept->squared;
        cutoff.id = last_kept->id;
        buffer.resize(keep);
        cutoff.discarded = true;
    }

    static void push(const Prefilter& candidate, std::size_t capacity,
                     std::vector<Prefilter>& buffer, PrefilterCutoff& cutoff) {
        if (!admits(candidate, cutoff)) return;
        buffer.push_back(candidate);
        if (buffer.size() >= capacity * 2) compact(buffer, capacity, cutoff);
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
            offer({distance_of(row, q), item.id, row}, limit, best);
        }
    }

    using EqualityValue = std::variant<std::int64_t, std::string_view>;

    static EqualityValue equality_value(const Value& value) {
        if (const auto* integer = std::get_if<std::int64_t>(&value)) return *integer;
        return std::string_view(std::get<std::string>(value));
    }

    // Build a bounded lookup for one low-cardinality scalar column in this
    // committed snapshot. A new snapshot starts with an empty lookup.
    const std::vector<std::uint32_t>* matching_positions(const ScalarEquality& key) const {
        if (key.column == primary_ && rows_.size() > equality_max_keys) return nullptr;
        if (!equality_column_) {
            if (!equality_rejected_.empty() && equality_rejected_[key.column]) return nullptr;
            for (std::size_t row = 0; row < rows_.size(); ++row) {
                // The snapshot rows own the text for the lifetime of this lookup.
                auto& positions = equality_rows_[equality_value(rows_[row][key.column])];
                if (equality_rows_.size() > equality_max_keys) {
                    equality_rows_.clear();
                    if (equality_rejected_.empty()) equality_rejected_.resize(rows_.front().size());
                    equality_rejected_[key.column] = true;
                    return nullptr;
                }
                positions.push_back(static_cast<std::uint32_t>(row));
            }
            equality_column_ = key.column;
        }
        if (*equality_column_ != key.column || equality_rows_.empty()) return nullptr;
        static const std::vector<std::uint32_t> empty;
        const auto it = equality_rows_.find(equality_value(key.value));
        return it == equality_rows_.end() ? &empty : &it->second;
    }

    void grouped_exact(const double* q, std::size_t limit, bool filtered, const Predicate& filter,
                       std::priority_queue<Candidate>& best, const std::optional<ScalarEquality>& equality) const {
        const auto* positions = equality ? matching_positions(*equality) : nullptr;
        if (positions && positions->size() < equal_vectors_.size()) {
            for (const auto row : *positions)
                offer({distance_of(row, q), ids_[row], row}, limit, best);
            return;
        }
        for (const auto& group : equal_vectors_) {
            const auto distance = distance_of(group.front(), q);
            for (const auto row : group) {
                const Candidate candidate{distance, ids_[row], row};
                // Later group members share the distance and have larger IDs.
                if (best.size() == limit && !(candidate < best.top())) break;
                if (!filtered || filter(rows_[row])) offer(candidate, limit, best);
            }
        }
    }

    void geometry_exact(const double* q, std::size_t limit, bool filtered, const Predicate& filter,
                        std::priority_queue<Candidate>& best,
                        const std::optional<ScalarEquality>& equality) const {
        const auto* positions = equality ? matching_positions(*equality) : nullptr;
        if (positions && positions->size() < 4 * blocks_.size()) {
            for (const auto row : *positions)
                offer({distance_of(row, q), ids_[row], row}, limit, best);
            return;
        }
        block_exact(q, limit, best, nullptr, filtered ? &filter : nullptr);
    }

    void exact_scan(const float* qf, const double* qd, std::size_t limit, bool filtered,
                    const Predicate& filter, std::priority_queue<Candidate>& best,
                    const std::optional<ScalarEquality>& equality) const {
        const std::size_t total = rows_.size();
        const std::size_t dims = dimensions_;
        const auto* positions = equality ? matching_positions(*equality) : nullptr;
        const std::size_t eligible_bound = positions ? positions->size() : total;
        if (eligible_bound == 0) return;
        limit = std::min(limit, eligible_bound);
        // In a well-separated index, use bounds for large equality groups.
        // Small groups can scan their precomputed positions directly.
        if (positions && !blocks_.empty() && eligible_bound > 4 * blocks_.size()) {
            block_exact(qd, limit, best, positions);
            return;
        }
        const std::size_t capacity = std::min(eligible_bound, candidate_capacity(limit));
        std::vector<Prefilter> buffer;
        buffer.reserve(std::min(eligible_bound, capacity * 2 + 3));
        PrefilterCutoff cutoff;
        const auto each_eligible = [&](const auto& visit_row) {
            if (positions) {
                for (const auto row : *positions) visit_row(row);
            } else {
                for (std::size_t row = 0; row < total; ++row)
                    if (!filtered || filter(rows_[row])) visit_row(row);
            }
        };

#if MVD_X86
        if (!packed_.empty()
            && packed_exact(qf, qd, limit, capacity, !filtered, each_eligible, positions, buffer, best))
            return;
        if (have_avx2()) {
            if (!filtered) sweep(qf, capacity, buffer, cutoff);
            else each_eligible([&](std::size_t row) {
                push(Prefilter::make(single_row(qf, scan_coordinates(row), dims), ids_[row],
                      static_cast<std::uint32_t>(row)), capacity, buffer, cutoff);
            });
        } else
#endif
        {
            each_eligible([&](std::size_t row) {
                push(Prefilter::make(scalar_squared(scan_coordinates(row), qf, dims), ids_[row],
                      static_cast<std::uint32_t>(row)), capacity, buffer, cutoff);
            });
        }
        refine(buffer, qd, limit, best);
        if (!cutoff.discarded) return;

        // Bound the rounding error of subtract, square and nonnegative sum.
        // The longest accumulation is at most dims additions; 2*dims+16
        // float epsilons cover the products and both float/double rounding
        // with margin. A normal float minimum per operation also covers
        // subnormal rounding. Uncertain bounds always take the exact path.
        const double operations = 2.0 * dims + 16.0;
        const double relative = operations * std::numeric_limits<float>::epsilon();
        if (relative < 0.25 && std::isfinite(cutoff.squared) && best.size() == limit) {
            const double lower = cutoff.squared * (1.0 - relative)
                - operations * std::numeric_limits<float>::min();
            const double kth = best.top().distance;
            // Strict inequality is necessary to retain ties by primary key.
            if (kth * kth < lower) return;
        }
        best = {};
        each_eligible([&](std::size_t row) {
            offer({distance_of(row, qd), ids_[row], row}, limit, best);
        });
    }

#if MVD_X86
    static bool have_avx2() {
        static const bool enabled = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
        return enabled;
    }

    static bool have_vnni() {
        static const bool enabled = __builtin_cpu_supports("avxvnni")
            && std::getenv("MVD_DISABLE_VNNI") == nullptr;
        return enabled;
    }

    // Parallelise subtraction and squaring. Accumulate in the SQL evaluator's
    // original dimension order, including across each vector boundary.
    __attribute__((target("avx2,no-fma")))
    static double distance_avx2(const char* v, const double* q, std::size_t n) {
        double squared = 0;
        std::size_t d = 0;
        for (; d + 4 <= n; d += 4) {
            // memcpy reads unaligned WAL payloads as byte sequences.
            __m128 unpacked;
            std::memcpy(&unpacked, v + d * sizeof(float), sizeof unpacked);
            const auto coordinates = _mm256_cvtps_pd(unpacked);
            const auto delta = _mm256_sub_pd(coordinates, _mm256_loadu_pd(q + d));
            std::array<double, 4> terms;
            _mm256_storeu_pd(terms.data(), _mm256_mul_pd(delta, delta));
            for (auto term : terms) squared += term;
        }
        for (; d < n; ++d) {
            float coordinate;
            std::memcpy(&coordinate, v + d * sizeof(float), sizeof coordinate);
            const double delta = static_cast<double>(coordinate) - q[d];
            squared += delta * delta;
        }
        return std::sqrt(squared);
    }

    __attribute__((target("avx2"), always_inline))
    static inline int reduce_int(__m256i sum) {
        auto halves = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
        halves = _mm_hadd_epi32(halves, halves);
        halves = _mm_hadd_epi32(halves, halves);
        return _mm_cvtsi128_si32(halves);
    }

    __attribute__((target("avx2")))
    static int packed_dot(const std::int8_t* row, const std::int8_t* q, std::size_t dims, int bias) {
        auto sum = _mm256_setzero_si256();
        const auto ones = _mm256_set1_epi16(1);
        for (std::size_t d = 0; d < dims; d += 32) {
            const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + d));
            const auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + d));
            const auto pairs = _mm256_maddubs_epi16(a, b);
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, ones));
        }
        return (reduce_int(sum) - bias) * 2;
    }

    template<std::size_t FixedDimensions = 0>
    __attribute__((target("avx2,avxvnni")))
    static int packed_dot_vnni(const std::int8_t* row, const std::int8_t* q, std::size_t dims, int bias) {
        auto sum = _mm256_setzero_si256();
        const auto count = FixedDimensions ? FixedDimensions : dims;
        for (std::size_t d = 0; d < count; d += 32) {
            const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + d));
            const auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + d));
            sum = _mm256_dpbusd_avx_epi32(sum, a, b);
        }
        return reduce_int(sum) - bias;
    }

    __attribute__((target("avx2,avxvnni"), always_inline))
    static inline __m256i dot_lanes_128(const std::int8_t* bytes,
                                        __m256i q0, __m256i q1, __m256i q2, __m256i q3) {
        const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bytes));
        const auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bytes + 32));
        const auto c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bytes + 64));
        const auto d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bytes + 96));
        auto lo = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), a, q0);
        auto hi = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), c, q2);
        lo = _mm256_dpbusd_avx_epi32(lo, b, q1);
        hi = _mm256_dpbusd_avx_epi32(hi, d, q3);
        return _mm256_add_epi32(lo, hi);
    }

    __attribute__((target("avx2,avxvnni")))
    void sweep_packed_128(const std::int8_t* q, int adjusted_norm, std::size_t capacity,
                          std::vector<Prefilter>& buffer, PrefilterCutoff& cutoff) const {
        const auto q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q));
        const auto q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 32));
        const auto q2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 64));
        const auto q3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 96));
        const auto count = rows_.size();
        const auto query_norm = _mm_set1_epi32(adjusted_norm);
        std::size_t row = 0;
        for (; row + 4 <= count; row += 4) {
            const auto* bytes = packed_.data() + row * 128;
            const auto a = dot_lanes_128(bytes, q0, q1, q2, q3);
            const auto b = dot_lanes_128(bytes + 128, q0, q1, q2, q3);
            const auto c = dot_lanes_128(bytes + 256, q0, q1, q2, q3);
            const auto d = dot_lanes_128(bytes + 384, q0, q1, q2, q3);
            // Reduce each row's dot product into one of four lanes.
            const auto halves = _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
            const auto dots = _mm_add_epi32(_mm256_castsi256_si128(halves), _mm256_extracti128_si256(halves, 1));
            const auto norms = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_norm_.data() + row));
            const auto squared = _mm_cvtepi32_ps(_mm_sub_epi32(_mm_add_epi32(norms, query_norm), _mm_slli_epi32(dots, 1)));
            unsigned matches = static_cast<unsigned>(_mm_movemask_ps(_mm_cmple_ps(squared, _mm_set1_ps(cutoff.squared))));
            if (matches == 0) continue;
            std::array<float, 4> distances;
            _mm_storeu_ps(distances.data(), squared);
            while (matches) {
                const unsigned lane = static_cast<unsigned>(__builtin_ctz(matches));
                const auto hit = row + lane;
                // push rechecks the cutoff after any earlier lane compacts the buffer.
                push(Prefilter::make(distances[lane], ids_[hit], static_cast<std::uint32_t>(hit)), capacity, buffer, cutoff);
                matches &= matches - 1;
            }
        }
        for (; row < count; ++row) {
            const int dot = reduce_int(dot_lanes_128(packed_.data() + row * 128, q0, q1, q2, q3));
            const float squared = static_cast<float>(packed_norm_[row] + adjusted_norm - 2 * dot);
            if (squared <= cutoff.squared)
                push(Prefilter::make(squared, ids_[row], static_cast<std::uint32_t>(row)), capacity, buffer, cutoff);
        }
    }

    // Filtered counterpart of sweep_packed_128: the eligible rows arrive as
    // scattered positions, so each of the four lanes loads its own row, but the
    // four dot products are still reduced together in one hadd tree. Only the
    // integer accumulation order inside a lane changes, and integer addition is
    // exact, so every lane reports the same value as the single row path.
    __attribute__((target("avx2,avxvnni")))
    void sweep_packed_rows_128(const std::uint32_t* positions, std::size_t count,
                               const std::int8_t* q, int adjusted_norm, std::size_t capacity,
                               std::vector<Prefilter>& buffer, PrefilterCutoff& cutoff) const {
        const auto q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q));
        const auto q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 32));
        const auto q2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 64));
        const auto q3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 96));
        const auto query_norm = _mm_set1_epi32(adjusted_norm);
        std::size_t i = 0;
        for (; i + 4 <= count; i += 4) {
            const auto r0 = positions[i];
            const auto r1 = positions[i + 1];
            const auto r2 = positions[i + 2];
            const auto r3 = positions[i + 3];
            const auto a = dot_lanes_128(packed_.data() + static_cast<std::size_t>(r0) * 128, q0, q1, q2, q3);
            const auto b = dot_lanes_128(packed_.data() + static_cast<std::size_t>(r1) * 128, q0, q1, q2, q3);
            const auto c = dot_lanes_128(packed_.data() + static_cast<std::size_t>(r2) * 128, q0, q1, q2, q3);
            const auto d = dot_lanes_128(packed_.data() + static_cast<std::size_t>(r3) * 128, q0, q1, q2, q3);
            const auto halves = _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
            const auto dots = _mm_add_epi32(_mm256_castsi256_si128(halves),
                                            _mm256_extracti128_si256(halves, 1));
            const auto norms = _mm_setr_epi32(packed_norm_[r0], packed_norm_[r1],
                                              packed_norm_[r2], packed_norm_[r3]);
            const auto squared = _mm_cvtepi32_ps(
                _mm_sub_epi32(_mm_add_epi32(norms, query_norm), _mm_slli_epi32(dots, 1)));
            unsigned matches = static_cast<unsigned>(
                _mm_movemask_ps(_mm_cmple_ps(squared, _mm_set1_ps(cutoff.squared))));
            if (matches == 0) continue;
            std::array<float, 4> distances;
            _mm_storeu_ps(distances.data(), squared);
            while (matches) {
                const unsigned lane = static_cast<unsigned>(__builtin_ctz(matches));
                const auto hit = positions[i + lane];
                push(Prefilter::make(distances[lane], ids_[hit], hit), capacity, buffer, cutoff);
                matches &= matches - 1;
            }
        }
        for (; i < count; ++i) {
            const auto hit = positions[i];
            const int dot = reduce_int(
                dot_lanes_128(packed_.data() + static_cast<std::size_t>(hit) * 128, q0, q1, q2, q3));
            const float squared = static_cast<float>(packed_norm_[hit] + adjusted_norm - 2 * dot);
            if (squared <= cutoff.squared)
                push(Prefilter::make(squared, ids_[hit], hit), capacity, buffer, cutoff);
        }
    }

    // Compute the dot with biased row coordinates. The caller accounts
    // for the bias and the doubled row step when computing the squared norm.
    __attribute__((target("avx2"), always_inline))
    static inline __m256i dot_lanes_avx2_128(const std::int8_t* p, __m256i q0,
                                             __m256i q1, __m256i q2, __m256i q3) {
        const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        const auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32));
        const auto c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 64));
        const auto d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 96));
        const auto x = _mm256_maddubs_epi16(a, q0);
        const auto y = _mm256_maddubs_epi16(b, q1);
        const auto z = _mm256_maddubs_epi16(c, q2);
        const auto w = _mm256_maddubs_epi16(d, q3);
        const auto ones = _mm256_set1_epi16(1);
        return _mm256_add_epi32(_mm256_add_epi32(_mm256_madd_epi16(x, ones), _mm256_madd_epi16(y, ones)),
                               _mm256_add_epi32(_mm256_madd_epi16(z, ones), _mm256_madd_epi16(w, ones)));
    }

    template<bool Filtered>
    __attribute__((target("avx2")))
    void sweep_packed_avx2_128(const std::uint32_t* positions, std::size_t count,
                               const std::int8_t* q, int norm, std::size_t capacity,
                               std::vector<Prefilter>& buffer, PrefilterCutoff& cutoff) const {
        const auto q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q));
        const auto q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 32));
        const auto q2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 64));
        const auto q3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 96));
        const auto query_norm = _mm_set1_epi32(norm);
        // For 128 coordinates the maximum squared integer distance is
        // 128 * 255^2, which is exact in float32. Compare before converting.
        const auto cutoff_lanes = [&]() __attribute__((target("avx2"))) {
            return _mm_set1_epi32(cutoff.discarded
                ? static_cast<int>(cutoff.squared) : std::numeric_limits<int>::max());
        };
        auto threshold = cutoff_lanes();
        std::size_t i = 0;
        for (; i + 4 <= count; i += 4) {
            const std::size_t r0 = Filtered ? positions[i]     : i;
            const std::size_t r1 = Filtered ? positions[i + 1] : i + 1;
            const std::size_t r2 = Filtered ? positions[i + 2] : i + 2;
            const std::size_t r3 = Filtered ? positions[i + 3] : i + 3;
            const auto a = dot_lanes_avx2_128(packed_.data() + r0 * 128, q0, q1, q2, q3);
            const auto b = dot_lanes_avx2_128(packed_.data() + r1 * 128, q0, q1, q2, q3);
            const auto c = dot_lanes_avx2_128(packed_.data() + r2 * 128, q0, q1, q2, q3);
            const auto d = dot_lanes_avx2_128(packed_.data() + r3 * 128, q0, q1, q2, q3);
            const auto halves = _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
            const auto dots = _mm_add_epi32(_mm256_castsi256_si128(halves),
                                            _mm256_extracti128_si256(halves, 1));
            const auto norms = Filtered
                ? _mm_setr_epi32(packed_norm_[r0], packed_norm_[r1], packed_norm_[r2], packed_norm_[r3])
                : _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_norm_.data() + i));
            const auto squared = _mm_sub_epi32(_mm_add_epi32(norms, query_norm), _mm_slli_epi32(dots, 2));
            unsigned matches = 15u ^ static_cast<unsigned>(
                _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(squared, threshold))));
            if (matches == 0) continue;
            std::array<int, 4> distances;
            _mm_storeu_si128(reinterpret_cast<__m128i*>(distances.data()), squared);
            while (matches) {
                const unsigned lane = static_cast<unsigned>(__builtin_ctz(matches));
                const auto row = Filtered ? positions[i + lane] : i + lane;
                push(Prefilter::make(static_cast<float>(distances[lane]), ids_[row], static_cast<std::uint32_t>(row)),
                     capacity, buffer, cutoff);
                matches &= matches - 1;
            }
            threshold = cutoff_lanes();
        }
        for (; i < count; ++i) {
            const auto row = Filtered ? positions[i] : i;
            const int dot = reduce_int(dot_lanes_avx2_128(packed_.data() + row * 128, q0, q1, q2, q3));
            const float squared = static_cast<float>(packed_norm_[row] + norm - 4 * dot);
            if (squared <= cutoff.squared)
                push(Prefilter::make(squared, ids_[row], static_cast<std::uint32_t>(row)), capacity, buffer, cutoff);
        }
    }

    template<class EachEligible>
    bool packed_exact(const float* qf, const double* qd, std::size_t limit,
                      std::size_t capacity, bool all_rows, const EachEligible& each_eligible,
                      const std::vector<std::uint32_t>* positions,
                      std::vector<Prefilter>& buffer, std::priority_queue<Candidate>& best) const {
        std::array<std::int8_t, 1024> query;
        int norm = 0, sum = 0;
        double query_residual = 0;
        for (std::size_t d = 0; d < dimensions_; ++d) {
            // Round half away from zero in place of std::round: the argument is
            // at most a couple of hundred in magnitude, so adding half a unit and
            // truncating is exact and avoids a libm call per dimension.
            const double scaled = qf[d] / packed_step_;
            if (!std::isfinite(scaled) || scaled < -128.0 || scaled > 128.0) return false;
            const int code = static_cast<int>(scaled < 0 ? scaled - 0.5 : scaled + 0.5);
            if (code > 127 || code < -127) return false;
            query[d] = static_cast<std::int8_t>(code);
            norm += code * code;
            sum += code;
            const double delta = static_cast<double>(qf[d]) - static_cast<double>(code) * packed_step_;
            query_residual += delta * delta;
        }
        auto dot = packed_dot;
        const bool vnni = have_vnni();
        if (vnni) {
            dot = packed_dot_vnni<>;
            if (dimensions_ == 128) dot = packed_dot_vnni<128>;
        }
        const int bias = (vnni ? 128 : 64) * sum;
        // The reverse triangle inequality turns the quantisation error into a
        // margin: |exact - coded| is at most the row residual plus the query
        // residual, both measured at build and encode time rather than assumed
        // at the half-step worst case. That is roughly three times tighter here,
        // which is what lets the retained window stay small. `margin` still
        // covers the float cutoff and the scalar double computation.
        const double margin = (4.0 * dimensions_ + 16.0) * std::numeric_limits<double>::epsilon();
        const double row_error = static_cast<double>(packed_residual_) / packed_step_ * (1.0 + margin);
        const double query_error = std::sqrt(query_residual) / packed_step_ * (1.0 + margin);
        const double error = row_error + query_error;
        const double scale = packed_step_ * (1.0 - margin);
        const auto lower_bound = [&](float squared) {
            return (std::sqrt(squared * (1.0 - std::numeric_limits<float>::epsilon())) - error) * scale;
        };

        const auto sweep = [&](std::size_t window, PrefilterCutoff& cutoff) {
            if (all_rows && dimensions_ == 128) {
                if (vnni) sweep_packed_128(query.data(), norm + 2 * bias, window, buffer, cutoff);
                else sweep_packed_avx2_128<false>(nullptr, rows_.size(), query.data(), norm + 4 * bias,
                                                 window, buffer, cutoff);
            } else if (positions && dimensions_ == 128 && !positions->empty()) {
                if (vnni) sweep_packed_rows_128(positions->data(), positions->size(), query.data(),
                                                norm + 2 * bias, window, buffer, cutoff);
                else sweep_packed_avx2_128<true>(positions->data(), positions->size(), query.data(),
                                                norm + 4 * bias, window, buffer, cutoff);
            } else {
                each_eligible([&](std::size_t row) {
                    const int squared = packed_norm_[row] + norm - 2 *
                        dot(packed_.data() + row * dimensions_, query.data(), dimensions_, bias);
                    push(Prefilter::make(static_cast<float>(squared), ids_[row],
                                         static_cast<std::uint32_t>(row)),
                         window, buffer, cutoff);
                });
            }
        };
        const auto refine_survivors = [&] {
            for (const auto& item : buffer) {
                if (best.size() == limit && best.top().distance < lower_bound(item.squared)) continue;
                offer({distance_of(item.row, qd), item.id, item.row}, limit, best);
            }
        };
        PrefilterCutoff cutoff;
        sweep(capacity, cutoff);
        if (buffer.size() > limit) {
            // Seeding with the nearest packed rows tightens exact refinement.
            std::nth_element(buffer.begin(), buffer.begin() + static_cast<std::ptrdiff_t>(limit),
                             buffer.end());
        }
        refine_survivors();
        if (!cutoff.discarded) return true;
        if (best.size() == limit) {
            const auto radius = best.top().distance;
            if (radius < lower_bound(cutoff.squared)) return true;

            // Reuse the first exact radius for one more pass. Search the
            // integer domain with exactly the same rounded distance bound.
            std::size_t low = 0, high = 255 * 255 * dimensions_ + 1;
            while (high - low > 1) {
                const auto middle = low + (high - low) / 2;
                if (lower_bound(static_cast<float>(middle)) <= radius) low = middle;
                else high = middle;
            }
            PrefilterCutoff radius_cutoff;
            // Include every row at the last admissible distance, even when
            // its primary key is INT64_MAX.
            radius_cutoff.squared = std::nextafter(static_cast<float>(low),
                                                  std::numeric_limits<float>::infinity());
            radius_cutoff.discarded = true;
            buffer.clear();
            const auto eligible = positions ? positions->size() : rows_.size();
            // The upper bound on eligible rows prevents compaction here.
            sweep(eligible, radius_cutoff);
            best = {};
            refine_survivors();
            if (best.size() == limit) return true;
        }
        buffer.clear();
        best = {};
        return false;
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
               PrefilterCutoff& cutoff) const {
        const std::size_t total = rows_.size();
        const std::size_t dims = dimensions_;
        std::size_t row = 0;
        for (; row + 4 <= total; row += 4) {
            const float* p0 = scan_coordinates(row + 0);
            const float* p1 = scan_coordinates(row + 1);
            const float* p2 = scan_coordinates(row + 2);
            const float* p3 = scan_coordinates(row + 3);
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
            push(Prefilter::make(s0, ids_[row + 0], static_cast<std::uint32_t>(row + 0)),
                 capacity, buffer, cutoff);
            push(Prefilter::make(s1, ids_[row + 1], static_cast<std::uint32_t>(row + 1)),
                 capacity, buffer, cutoff);
            push(Prefilter::make(s2, ids_[row + 2], static_cast<std::uint32_t>(row + 2)),
                 capacity, buffer, cutoff);
            push(Prefilter::make(s3, ids_[row + 3], static_cast<std::uint32_t>(row + 3)),
                 capacity, buffer, cutoff);
        }
        for (; row < total; ++row) {
            const float s = single_row(q, scan_coordinates(row), dims);
            push(Prefilter::make(s, ids_[row], static_cast<std::uint32_t>(row)),
                 capacity, buffer, cutoff);
        }
    }
#endif

    void partition(std::size_t lo, std::size_t hi, std::size_t axis) {
        if (hi - lo <= leaf) return;
        const auto mid = lo + (hi - lo) / 2;
        std::nth_element(rows_.begin() + lo, rows_.begin() + mid, rows_.begin() + hi,
                         [&](const Row& a, const Row& b) {
            const auto x = coordinate(a, axis);
            const auto y = coordinate(b, axis);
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
        offer({distance_of(row, q), ids_[row], row}, limit, best);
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
    std::shared_ptr<const char> mapping_;
    std::size_t dimensions_ = 0;
    std::size_t bytes_ = 0;
    std::size_t budget_ = 0;
    bool deferred_text_ = false;
    std::vector<std::vector<std::uint32_t>> equal_vectors_;
    std::vector<std::uint32_t> geometry_rows_;
    std::vector<Block> blocks_;
    std::vector<float> box_min_, box_max_;
    std::vector<Row> rows_;
    mutable std::array<Vector, 4> scratch_;
    mutable std::optional<std::size_t> equality_column_;
    mutable std::vector<bool> equality_rejected_;
    mutable std::map<EqualityValue, std::vector<std::uint32_t>> equality_rows_;
    double packed_step_ = 0;
    // Upper bound on the norm of the per-row float32 to int8 residual, real units.
    float packed_residual_ = 0;
    std::vector<std::int8_t> packed_;
    std::vector<int> packed_norm_;
    std::vector<float> coords_;
    std::vector<std::int64_t> ids_;
};

} // namespace mvd
