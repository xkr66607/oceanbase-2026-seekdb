#include "sql.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <ostream>
#include <set>
#include <string_view>
#include <system_error>
#include <utility>

namespace mvd {
namespace {

enum class TokenType { Word, Name, String, Number, Symbol, End };

struct Token {
    TokenType type;
    std::string text;
};

[[noreturn]] void syntax(const std::string& message) {
    throw SqlError("SYNTAX", message);
}

bool space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

bool digit(char c) { return c >= '0' && c <= '9'; }
bool letter(char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_'; }

std::string lower(std::string s) {
    for (auto& c : s) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a' - 'A'));
    return s;
}

// Clinger's fast path for a plain decimal literal, restricted to the inputs
// whose float result can be proved to be the correctly rounded one.
// Converting the mantissa, representing the scale and multiplying each
// introduce at most half an ULP at their respective precisions. Reject values
// within eight double ULPs of an FP32 midpoint before the conversion.
// std::from_chars handles the excluded cases.
bool plain_coordinate(const char*& cursor, const char* end, float& value) {
    static constexpr double powers[] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11,
                                       1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
    static constexpr double inverse[] = {
        1e0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11,
        1e-12, 1e-13, 1e-14, 1e-15, 1e-16, 1e-17, 1e-18, 1e-19, 1e-20, 1e-21, 1e-22};
    const char* at = cursor;
    const bool negative = at != end && *at == '-';
    at += negative;
    if (at == end) return false;
    // One unsigned range check per byte, and the 19-digit guard is left to the
    // shared tail instead of being tested on every iteration. The accepted
    // language is unchanged; only the per-digit work shrinks.
    unsigned digit = static_cast<unsigned>(*at) - '0';
    if (digit > 9u) return false;
    std::uint64_t mantissa = digit;
    unsigned digits = 1;
    ++at;
    while (at != end) {
        digit = static_cast<unsigned>(*at) - '0';
        if (digit > 9u) break;
        // Beyond 19 digits the mantissa could wrap, so bail out to from_chars.
        if (++digits > 19) return false;
        mantissa = mantissa * 10 + digit;
        ++at;
    }
    int exponent = 0;
    if (at != end && *at == '.') {
        ++at;
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        // Appending eight digits keeps this mantissa within the 19-digit cap.
        if (digits <= 11 && end - at >= 8) {
            std::uint64_t bytes;
            std::memcpy(&bytes, at, sizeof bytes);
            constexpr std::uint64_t nibbles = 0x0f0f0f0f0f0f0f0fULL;
            const auto low = bytes & nibbles;
            const auto high = ((bytes >> 4) ^ 0x0303030303030303ULL) & nibbles;
            // ASCII digits have high nibble 3 and low nibble at most 9.
            // The sums set the top bit of each invalid byte without carrying.
            const auto bad = ((high + 0x7f7f7f7f7f7f7f7fULL) | (low + 0x7676767676767676ULL))
                             & 0x8080808080808080ULL;
            const auto count = bad ? static_cast<unsigned>(__builtin_ctzll(bad)) / 8 : 8U;
            if (count != 0) {
                static constexpr std::uint32_t decimal[] = {
                    1U, 10U, 100U, 1000U, 10000U, 100000U, 1000000U, 10000000U, 100000000U};
                // Shift away non-digits and pad the start with zero digits.
                // Fold single digits into pairs, pairs into groups of four,
                // then the two groups into one base-ten integer.
                auto block = low << ((8 - count) * 8);
                block = (block * 10 + (block >> 8)) & 0x00ff00ff00ff00ffULL;
                block = (block * 100 + (block >> 16)) & 0x0000ffff0000ffffULL;
                mantissa = mantissa * decimal[count]
                    + static_cast<std::uint32_t>(block * 10000 + (block >> 32));
                digits += count;
                exponent -= static_cast<int>(count);
                at += count;
            }
        }
#endif
        while (at != end) {
            digit = static_cast<unsigned>(*at) - '0';
            if (digit > 9u) break;
            if (++digits > 19) return false;
            mantissa = mantissa * 10 + digit;
            --exponent;
            ++at;
        }
    }
    if (at != end && (*at == 'e' || *at == 'E')) {
        const char* const mark = at++;
        bool negative_exponent = false;
        if (at != end && (*at == '+' || *at == '-')) {
            negative_exponent = *at == '-';
            ++at;
        }
        if (at == end) {
            at = mark;
            return false;
        }
        digit = static_cast<unsigned>(*at) - '0';
        if (digit > 9u) {
            at = mark;
            return false;
        }
        int extra = static_cast<int>(digit);
        ++at;
        while (at != end) {
            digit = static_cast<unsigned>(*at) - '0';
            if (digit > 9u) break;
            if (extra < 1000) extra = extra * 10 + static_cast<int>(digit);
            ++at;
        }
        exponent += negative_exponent ? -extra : extra;
    }
    if (exponent < -22 || exponent > 22) return false;
    // At most 19 digits fit in uint64_t. The resulting nonzero value is
    // normal in both formats. Defer overflow-edge rounding to from_chars.
    const double scaled = static_cast<double>(mantissa)
        * (exponent < 0 ? inverse[-exponent] : powers[exponent]);
    if (exponent > 19 && scaled >= static_cast<double>(std::numeric_limits<float>::max())) return false;
    std::uint64_t bits = 0;
    static_assert(sizeof bits == sizeof scaled, "double is 64 bit");
    std::memcpy(&bits, &scaled, sizeof bits);
    constexpr std::uint64_t midpoint = std::uint64_t{1} << 28;
    const auto low = bits & (2 * midpoint - 1);
    if (low - (midpoint - 8) <= 16) return false;
    const float rounded = static_cast<float>(scaled);
    value = negative ? -rounded : rounded;
    cursor = at;
    return true;
}

class Lexer {
public:
    explicit Lexer(std::string_view input) : input_(input) {}

    Token next() {
        skip();
        if (at_ == input_.size()) return {TokenType::End, {}};
        const auto c = peek();
        if (letter(c)) {
            const auto start = at_++;
            while (letter(peek()) || digit(peek()) || peek() == '$') ++at_;
            return {TokenType::Word, lower(std::string(input_.substr(start, at_ - start)))};
        }
        if (c == '\'' || c == char(96)) return quote(c);
        if (digit(c) || ((c == '-' || c == '+') && (digit(peek(1)) || peek(1) == '.'))
            || (c == '.' && digit(peek(1)))) return number();
        if (std::string_view("(),;[]*=<>").find(c) != std::string_view::npos) {
            std::string symbol(1, c);
            ++at_;
            if ((c == '<' || c == '>') && peek() == '=') {
                symbol += '=';
                ++at_;
            }
            return {TokenType::Symbol, std::move(symbol)};
        }
        syntax("unexpected character at byte " + std::to_string(at_));
    }

    // Fast path for a plain numeric array. Parsing resumes from the current scan
    // position (just past the '[' token) and consumes through the closing ']',
    // without materialising one token per coordinate. Anything unexpected
    // restores the position and reports failure so the caller can fall back to
    // the token based parser.
    bool fast_vector(Vector& out) {
        const char* const start = input_.data();
        const char* const end = start + input_.size();
        const char* cursor = start + at_;
        out.clear();
        while (cursor != end) {
            while (cursor != end && space(*cursor)) ++cursor;
            float value = 0.0F;
            if (!plain_coordinate(cursor, end, value)) {
                const auto result = std::from_chars(cursor, end, value);
                if (result.ec != std::errc{} || !std::isfinite(value)) return false;
                cursor = result.ptr;
            }
            out.push_back(value);
            while (cursor != end && space(*cursor)) ++cursor;
            if (cursor == end) break;
            if (*cursor == ']') {
                at_ = static_cast<std::size_t>(cursor + 1 - start);
                return true;
            }
            if (*cursor != ',') break;
            ++cursor;
        }
        return false;
    }

private:
    char peek(std::size_t ahead = 0) const {
        return at_ + ahead < input_.size() ? input_[at_ + ahead] : '\0';
    }

    void skip() {
        while (at_ < input_.size()) {
            if (space(peek())) {
                ++at_;
            } else if (peek() == '-' && peek(1) == '-') {
                while (at_ < input_.size() && peek() != '\n') ++at_;
            } else if (peek() == '/' && peek(1) == '*') {
                const auto end = input_.find("*/", at_ + 2);
                if (end == std::string_view::npos) syntax("unterminated comment");
                at_ = end + 2;
            } else {
                break;
            }
        }
    }

    Token quote(char delimiter) {
        ++at_;
        const auto close = input_.find(delimiter, at_);
        if (close != std::string_view::npos && (close + 1 == input_.size() || input_[close + 1] != delimiter)) {
            const auto plain = input_.substr(at_, close - at_);
            if (delimiter != '\'' || plain.find('\\') == std::string_view::npos) {
                at_ = close + 1;
                if (delimiter != '\'') return {TokenType::Name, lower(std::string(plain))};
                return {TokenType::String, std::string(plain)};
            }
        }
        std::string s;
        while (at_ < input_.size()) {
            const char c = input_[at_++];
            if (c == delimiter) {
                if (peek() == delimiter) {
                    ++at_;
                    s += c;
                } else {
                    if (delimiter != '\'') return {TokenType::Name, lower(std::move(s))};
                    return {TokenType::String, std::move(s)};
                }
            } else if (c == '\\' && delimiter == '\'' && at_ < input_.size()) {
                const auto escaped = input_[at_++];
                switch (escaped) {
                case 'n': s += '\n'; break;
                case 'r': s += '\r'; break;
                case 't': s += '\t'; break;
                case '0': s += '\0'; break;
                case 'b': s += '\b'; break;
                case 'Z': s += char(26); break;
                default: s += escaped; break;
                }
            } else {
                s += c;
            }
        }
        syntax("unterminated quote");
    }

    Token number() {
        const auto start = at_;
        if (peek() == '+' || peek() == '-') ++at_;
        bool has_digit = false;
        while (digit(peek())) { ++at_; has_digit = true; }
        if (peek() == '.') {
            ++at_;
            while (digit(peek())) { ++at_; has_digit = true; }
        }
        if (!has_digit) syntax("expected a decimal number");
        if (peek() == 'e' || peek() == 'E') {
            ++at_;
            if (peek() == '+' || peek() == '-') ++at_;
            if (!digit(peek())) syntax("invalid decimal exponent");
            while (digit(peek())) ++at_;
        }
        return {TokenType::Number, std::string(input_.substr(start, at_ - start))};
    }

    std::string_view input_;
    std::size_t at_ = 0;
};

std::string_view without_plus(std::string_view s) {
    if (!s.empty() && s.front() == '+') s.remove_prefix(1);
    return s;
}

std::int64_t integer(std::string_view raw) {
    const auto s = without_plus(raw);
    std::int64_t value = 0;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), value);
    if (r.ec != std::errc{} || r.ptr != s.data() + s.size())
        throw SqlError("TYPE", "expected a signed 64-bit integer");
    return value;
}

float coordinate(const std::string& raw) {
    // Ordinary decimal literals take the locale-independent from_chars path.
    // Anything it does not consume exactly, or any non-finite result, falls
    // back to the original strtof validation so the accepted language is
    // unchanged.
    const char* first = raw.data();
    const char* last = first + raw.size();
    if (first != last && (*first == '-' || (*first >= '0' && *first <= '9'))) {
        float parsed = 0.0F;
        const auto result = std::from_chars(first, last, parsed);
        if (result.ec == std::errc{} && result.ptr == last && std::isfinite(parsed))
            return parsed;
    }

    char* end = nullptr;
    const float value = std::strtof(raw.c_str(), &end);
    if (end != raw.c_str() + raw.size() || !std::isfinite(value))
        throw SqlError("TYPE", "expected a finite float32 coordinate");
    return value;
}

std::size_t unicode_length(std::string_view s) {
    std::size_t length = 0;
    for (std::size_t i = 0; i < s.size(); ++length) {
        const unsigned char lead = static_cast<unsigned char>(s[i++]);
        if (lead < 0x80) continue;
        unsigned n, cp, minimum;
        if (lead >= 0xc2 && lead <= 0xdf) { n = 1; cp = lead & 31; minimum = 0x80; }
        else if (lead >= 0xe0 && lead <= 0xef) { n = 2; cp = lead & 15; minimum = 0x800; }
        else if (lead >= 0xf0 && lead <= 0xf4) { n = 3; cp = lead & 7; minimum = 0x10000; }
        else throw SqlError("TYPE", "invalid UTF-8 string");
        if (s.size() - i < n) throw SqlError("TYPE", "truncated UTF-8 string");
        for (unsigned j = 0; j < n; ++j) {
            const auto c = static_cast<unsigned char>(s[i++]);
            if ((c & 0xc0) != 0x80) throw SqlError("TYPE", "invalid UTF-8 continuation");
            cp = (cp << 6) | (c & 63);
        }
        if (cp < minimum || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff))
            throw SqlError("TYPE", "invalid Unicode scalar value");
    }
    return length;
}

template<class Number>
std::string decimal(Number n) {
    char buf[64];
    auto r = std::to_chars(buf, buf + sizeof(buf), n);
    if (r.ec != std::errc{}) throw std::runtime_error("cannot format number");
    return std::string(buf, r.ptr);
}

std::string display(const Value& v) {
    if (const auto* n = std::get_if<std::int64_t>(&v)) return decimal(*n);
    if (const auto* s = std::get_if<std::string>(&v)) return escape_field(*s);
    if (const auto* d = std::get_if<double>(&v)) return decimal(*d);
    std::string result = "[";
    for (const float f : std::get<Vector>(v)) {
        if (result.size() > 1) result += ',';
        result += decimal(f);
    }
    result += ']';
    return result;
}

int compare(const Value& a, const Value& b) {
    if (const auto* left = std::get_if<std::int64_t>(&a)) {
        const auto right = std::get<std::int64_t>(b);
        return (*left > right) - (*left < right);
    }
    if (const auto* left = std::get_if<std::string>(&a)) return left->compare(std::get<std::string>(b));
    const auto left = std::get<double>(a);
    const auto right = std::get<double>(b);
    return (left > right) - (left < right);
}

enum class Op { Equal, Less, LessEqual, Greater, GreaterEqual };

struct Filter {
    std::size_t column;
    Op op;
    Value value;
};

std::optional<std::int64_t> primary_equality(const Schema& s, const std::vector<Filter>& filters) {
    for (const auto& filter : filters) {
        if (filter.column == s.primary && filter.op == Op::Equal)
            return std::get<std::int64_t>(filter.value);
    }
    return std::nullopt;
}

bool matches(const std::vector<Filter>& filters, const Row& row) {
    for (const auto& f : filters) {
        const auto cmp = compare(row[f.column], f.value);
        switch (f.op) {
        case Op::Equal: if (cmp != 0) return false; break;
        case Op::Less: if (cmp >= 0) return false; break;
        case Op::LessEqual: if (cmp > 0) return false; break;
        case Op::Greater: if (cmp <= 0) return false; break;
        case Op::GreaterEqual: if (cmp < 0) return false; break;
        }
    }
    return true;
}

struct RawExpr {
    enum class Form { Star, Column, Distance };
    Form form;
    std::string name;
    Vector query;
    std::string alias;
};

struct Expr {
    std::size_t column;
    std::optional<Vector> query;
    std::string label;
};

Expr bind_expr(RawExpr raw, const Schema& schema) {
    const auto column = schema.column(raw.name);
    if (raw.form == RawExpr::Form::Distance) {
        const auto& c = schema.columns[column];
        if (c.kind != Kind::Vector) throw SqlError("TYPE", "L2_DISTANCE requires a VECTOR column");
        if (c.size != raw.query.size()) throw SqlError("DIMENSION", "query vector dimension mismatch");
        return {column, std::move(raw.query), raw.alias.empty() ? "L2_DISTANCE" : std::move(raw.alias)};
    }
    return {column, std::nullopt, raw.alias.empty() ? schema.columns[column].name : std::move(raw.alias)};
}

Value evaluate(const Expr& e, const Row& row) {
    if (!e.query) return row[e.column];
    const auto& a = std::get<Vector>(row[e.column]);
    const auto& b = *e.query;
    double squared = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double delta = static_cast<double>(a[i]) - b[i];
        squared += delta * delta;
    }
    return std::sqrt(squared);
}

struct Order {
    Expr expr;
    std::optional<std::size_t> projected;
    bool descending;
};

struct ResultRow {
    std::int64_t primary;
    Row values;
    std::vector<Value> keys;
};

// ---------------------------------------------------------------------------
// Bounded-memory ORDER BY without LIMIT.
//
// Sorts in memory while the buffered rows fit in a small budget. Larger
// results are sorted in runs and written to a private directory below the
// database directory, then merged back with a bounded number of open files.
// Every run and merge pass uses the same comparator as the in-memory path, so
// the emitted sequence is identical to one full std::sort.
// ---------------------------------------------------------------------------

constexpr std::size_t sort_run_budget = 1024 * 1024;
constexpr std::size_t sort_merge_fan_in = 8;
constexpr std::size_t sort_write_buffer = 256 * 1024;

void sort_put32(std::string& b, std::uint32_t v) {
    for (unsigned i = 0; i < 32; i += 8) b.push_back(static_cast<char>(v >> i));
}

void sort_put64(std::string& b, std::uint64_t v) {
    for (unsigned i = 0; i < 64; i += 8) b.push_back(static_cast<char>(v >> i));
}

std::string unique_token() {
    static std::atomic<unsigned long long> counter{0};
    const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
    return "q" + std::to_string(ticks) + "-" + std::to_string(counter.fetch_add(1));
}

std::size_t sort_value_bytes(const Value& v) {
    if (const auto* s = std::get_if<std::string>(&v)) return s->size() + 64;
    if (const auto* vec = std::get_if<Vector>(&v)) return vec->size() * sizeof(float) + 64;
    return 64;
}

std::size_t sort_row_bytes(const ResultRow& row) {
    std::size_t bytes = 128;
    for (const auto& v : row.values) bytes += sort_value_bytes(v);
    for (const auto& v : row.keys) bytes += sort_value_bytes(v);
    return bytes;
}

void sort_encode_value(std::string& b, const Value& v) {
    switch (v.index()) {
    case 0:
        b.push_back(1);
        sort_put64(b, static_cast<std::uint64_t>(std::get<std::int64_t>(v)));
        break;
    case 1: {
        const auto& s = std::get<std::string>(v);
        b.push_back(2);
        sort_put32(b, static_cast<std::uint32_t>(s.size()));
        b += s;
        break;
    }
    case 2: {
        const auto& vec = std::get<Vector>(v);
        b.push_back(3);
        sort_put32(b, static_cast<std::uint32_t>(vec.size()));
        for (const float f : vec) {
            std::uint32_t bits;
            std::memcpy(&bits, &f, sizeof bits);
            sort_put32(b, bits);
        }
        break;
    }
    default: {
        std::uint64_t bits;
        const double d = std::get<double>(v);
        std::memcpy(&bits, &d, sizeof bits);
        b.push_back(4);
        sort_put64(b, bits);
        break;
    }
    }
}

class SortReader {
public:
    explicit SortReader(std::string_view data) : data_(data) {}

    unsigned char byte() {
        require(1);
        return static_cast<unsigned char>(data_[offset_++]);
    }
    std::uint32_t u32() {
        std::uint32_t v = 0;
        for (unsigned i = 0; i < 32; i += 8) v |= std::uint32_t(byte()) << i;
        return v;
    }
    std::uint64_t u64() {
        std::uint64_t v = 0;
        for (unsigned i = 0; i < 64; i += 8) v |= std::uint64_t(byte()) << i;
        return v;
    }
    std::string str() {
        const auto n = u32();
        require(n);
        std::string s(data_.substr(offset_, n));
        offset_ += n;
        return s;
    }
    Vector vec() {
        const auto n = u32();
        require(std::size_t(n) * sizeof(float));
        Vector v(n);
        for (auto& x : v) {
            const auto bits = u32();
            std::memcpy(&x, &bits, sizeof x);
        }
        return v;
    }
    Value value() {
        switch (byte()) {
        case 1: return static_cast<std::int64_t>(u64());
        case 2: return str();
        case 3: return vec();
        case 4: {
            const auto bits = u64();
            double d;
            std::memcpy(&d, &bits, sizeof d);
            return d;
        }
        default: throw SqlError("IO", "corrupt sort spill record");
        }
    }
    void finish() const {
        if (offset_ != data_.size()) throw SqlError("IO", "corrupt sort spill record");
    }

private:
    void require(std::size_t n) const {
        if (n > data_.size() - offset_) throw SqlError("IO", "corrupt sort spill record");
    }
    std::string_view data_;
    std::size_t offset_ = 0;
};

std::string sort_encode_row(const ResultRow& row) {
    std::string b;
    sort_put64(b, static_cast<std::uint64_t>(row.primary));
    sort_put32(b, static_cast<std::uint32_t>(row.values.size()));
    for (const auto& v : row.values) sort_encode_value(b, v);
    sort_put32(b, static_cast<std::uint32_t>(row.keys.size()));
    for (const auto& v : row.keys) sort_encode_value(b, v);
    return b;
}

ResultRow sort_decode_row(std::string_view data) {
    SortReader r(data);
    ResultRow row;
    row.primary = static_cast<std::int64_t>(r.u64());
    const auto values = r.u32();
    row.values.reserve(values);
    for (std::uint32_t i = 0; i < values; ++i) row.values.push_back(r.value());
    const auto keys = r.u32();
    row.keys.reserve(keys);
    for (std::uint32_t i = 0; i < keys; ++i) row.keys.push_back(r.value());
    r.finish();
    return row;
}

class SortWriter {
public:
    explicit SortWriter(const std::filesystem::path& path) : out_(path, std::ios::binary | std::ios::trunc) {
        if (!out_) throw SqlError("IO", "cannot create sort spill file");
    }
    void row(const ResultRow& r) {
        const auto record = sort_encode_row(r);
        sort_put32(buffer_, static_cast<std::uint32_t>(record.size()));
        buffer_ += record;
        if (buffer_.size() >= sort_write_buffer) flush();
    }
    void finish() {
        flush();
        out_.flush();
        if (!out_) throw SqlError("IO", "cannot write sort spill file");
    }

private:
    void flush() {
        if (buffer_.empty()) return;
        out_.write(buffer_.data(), static_cast<std::streamsize>(buffer_.size()));
        buffer_.clear();
        if (!out_) throw SqlError("IO", "cannot write sort spill file");
    }
    std::ofstream out_;
    std::string buffer_;
};

class SortRunReader {
public:
    explicit SortRunReader(const std::filesystem::path& path) : in_(path, std::ios::binary) {
        if (!in_) throw SqlError("IO", "cannot open sort spill file");
    }
    bool next(ResultRow& row) {
        char header[4];
        in_.read(header, 4);
        const auto got = in_.gcount();
        if (got == 0 && in_.eof()) return false;
        if (got != 4) throw SqlError("IO", "corrupt sort spill file");
        std::uint32_t length = 0;
        for (unsigned i = 0; i < 32; i += 8) length |= std::uint32_t(static_cast<unsigned char>(header[i / 8])) << i;
        std::string record(length, '\0');
        in_.read(record.data(), static_cast<std::streamsize>(length));
        if (static_cast<std::uint32_t>(in_.gcount()) != length) throw SqlError("IO", "corrupt sort spill file");
        row = sort_decode_row(record);
        return true;
    }

private:
    std::ifstream in_;
};

class RowSorter {
public:
    using Compare = std::function<bool(const ResultRow&, const ResultRow&)>;

    RowSorter(std::filesystem::path base, Compare better) : base_(std::move(base)), better_(std::move(better)) {}
    ~RowSorter() { cleanup(); }
    RowSorter(const RowSorter&) = delete;
    RowSorter& operator=(const RowSorter&) = delete;

    void add(ResultRow&& row) {
        bytes_ += sort_row_bytes(row);
        rows_.push_back(std::move(row));
        if (bytes_ >= sort_run_budget) spill();
    }

    // Everything that can produce intermediate merge output happens here, so a
    // failure still leaves the response boundary intact: the caller has not sent
    // RESULT yet, and the statement answers with a single ERROR.
    void prepare() {
        if (active_.empty()) {
            std::sort(rows_.begin(), rows_.end(), better_);
            return;
        }
        if (!rows_.empty()) spill();
        while (active_.size() > sort_merge_fan_in) {
            std::vector<std::filesystem::path> merged;
            merged.reserve((active_.size() + sort_merge_fan_in - 1) / sort_merge_fan_in);
            for (std::size_t start = 0; start < active_.size(); start += sort_merge_fan_in) {
                const auto stop = std::min(start + sort_merge_fan_in, active_.size());
                std::vector<std::filesystem::path> group(active_.begin() + start, active_.begin() + stop);
                if (group.size() == 1) {
                    merged.push_back(std::move(group.front()));
                    continue;
                }
                const auto output = new_run_path();
                {
                    SortWriter writer(output);
                    merge_runs(group, [&](const ResultRow& row) { writer.row(row); });
                    writer.finish();
                }   // output flushed and closed before its inputs are released
                for (const auto& input : group) release(input);
                merged.push_back(output);
            }
            active_ = std::move(merged);
        }
    }

    // Streams the final result through the caller's sink. Only the bounded set
    // of prepared runs is merged here, so no complete result is written to disk.
    void emit(const std::function<void(const ResultRow&)>& sink) {
        if (active_.empty()) {
            for (const auto& row : rows_) sink(row);
            rows_.clear();
            return;
        }
        merge_runs(active_, [&](const ResultRow& row) { sink(row); });
    }

private:
    void ensure_directory() {
        if (!directory_.empty()) return;
        const auto parent = base_ / ".sort-tmp";
        std::error_code ignored;
        std::filesystem::create_directories(parent, ignored);
        for (unsigned attempt = 0; attempt < 16; ++attempt) {
            const auto candidate = parent / unique_token();
            if (std::filesystem::create_directories(candidate, ignored)) {
                directory_ = candidate;
                return;
            }
        }
        throw SqlError("IO", "cannot create sort temporary directory");
    }

    std::filesystem::path new_run_path() {
        ensure_directory();
        const auto path = directory_ / ("run-" + std::to_string(++sequence_) + ".tmp");
        owned_.push_back(path);
        return path;
    }

    // Drops a consumed input segment once its group output is complete and
    // closed. Only files owned by this query are touched; if the removal fails
    // the query-level cleanup retries it.
    void release(const std::filesystem::path& path) {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
        const auto it = std::find(owned_.begin(), owned_.end(), path);
        if (it != owned_.end()) owned_.erase(it);
    }

    void spill() {
        std::sort(rows_.begin(), rows_.end(), better_);
        const auto path = new_run_path();
        SortWriter writer(path);
        for (const auto& row : rows_) writer.row(row);
        writer.finish();
        active_.push_back(path);
        rows_.clear();
        bytes_ = 0;
    }

    template<class Emit>
    void merge_runs(const std::vector<std::filesystem::path>& runs, Emit emit) {
        std::vector<std::unique_ptr<SortRunReader>> readers;
        std::vector<ResultRow> current;
        readers.reserve(runs.size());
        current.reserve(runs.size());
        for (const auto& run : runs) {
            auto reader = std::make_unique<SortRunReader>(run);
            current.emplace_back();
            if (reader->next(current.back())) {
                readers.push_back(std::move(reader));
            } else {
                current.pop_back();
            }
        }
        // std::make_heap keeps the greatest element per comparator on top, so
        // invert the row order to get the smallest remaining row at the front.
        const auto less = [&](std::size_t a, std::size_t b) { return better_(current[b], current[a]); };
        std::vector<std::size_t> heap(readers.size());
        for (std::size_t i = 0; i < heap.size(); ++i) heap[i] = i;
        std::make_heap(heap.begin(), heap.end(), less);
        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end(), less);
            const auto index = heap.back();
            heap.pop_back();
            emit(current[index]);
            if (readers[index]->next(current[index])) {
                heap.push_back(index);
                std::push_heap(heap.begin(), heap.end(), less);
            }
        }
    }

    void cleanup() noexcept {
        std::error_code ignored;
        for (const auto& path : owned_) std::filesystem::remove(path, ignored);
        if (!directory_.empty()) {
            std::filesystem::remove(directory_, ignored);
            std::filesystem::remove(base_ / ".sort-tmp", ignored);
        }
    }

    std::filesystem::path base_;
    Compare better_;
    std::vector<ResultRow> rows_;
    std::size_t bytes_ = 0;
    std::vector<std::filesystem::path> active_;
    std::vector<std::filesystem::path> owned_;
    std::filesystem::path directory_;
    unsigned sequence_ = 0;
};

class Parser {
public:
    Parser(std::string_view sql, Database& db, ResultSink& out, bool approximate)
        : lexer_(sql), token_(lexer_.next()), db_(db), out_(out), approximate_(approximate) {}

    void run() {
        if (token_.type == TokenType::End) return;
        if (accept_symbol(";")) { end(); return; }
        if (accept_word("create")) create();
        else if (accept_word("insert")) insert();
        else if (accept_word("update")) update();
        else if (accept_word("delete")) erase();
        else if (accept_word("select")) select();
        else if (accept_word("begin")) { end(); db_.begin(); done(); }
        else if (accept_word("commit")) { end(); db_.commit(); done(); }
        else if (accept_word("rollback")) { end(); db_.rollback(); done(); }
        else throw SqlError("UNSUPPORTED", "unsupported SQL statement");
    }

private:
    void advance() { token_ = lexer_.next(); }
    bool word(const std::string& s) const { return token_.type == TokenType::Word && token_.text == s; }

    bool accept_word(const std::string& s) {
        if (!word(s)) return false;
        advance();
        return true;
    }

    bool accept_symbol(const std::string& s) {
        if (token_.type != TokenType::Symbol || token_.text != s) return false;
        advance();
        return true;
    }

    void require_word(const std::string& s) {
        if (!accept_word(s)) syntax("expected " + s);
    }

    void require_symbol(const std::string& s) {
        if (!accept_symbol(s)) syntax("expected " + s);
    }

    std::string take(TokenType type, const char* expected) {
        if (token_.type != type) syntax(expected);
        auto s = std::move(token_.text);
        advance();
        return s;
    }

    std::string name() {
        if (token_.type != TokenType::Name && token_.type != TokenType::Word) syntax("expected identifier");
        auto result = take(token_.type, "expected identifier");
        if (result.empty() || result.size() > 256) syntax("invalid identifier length");
        return result;
    }

    std::int64_t take_integer() {
        return integer(take(TokenType::Number, "expected integer"));
    }

    void end() {
        accept_symbol(";");
        if (token_.type != TokenType::End) syntax("unexpected tokens after statement");
    }

    void changed(std::uint64_t n) { out_.changed(n); }
    void done() { out_.done(); }

    static Vector vector_tokens(Lexer& lexer, std::size_t reserve) {
        auto t = lexer.next();
        if (t.type != TokenType::Symbol || t.text != "[") throw SqlError("TYPE", "expected a vector array");
        Vector result;
        if (fast_vectors_enabled()) {
            result.reserve(reserve);
            if (lexer.fast_vector(result)) {
                if (lexer.next().type != TokenType::End) throw SqlError("TYPE", "extra data after vector array");
                return result;
            }
            result.clear();
        }
        for (;;) {
            t = lexer.next();
            if (t.type != TokenType::Number) throw SqlError("TYPE", "expected a finite vector coordinate");
            result.push_back(coordinate(t.text));
            t = lexer.next();
            if (t.type == TokenType::Symbol && t.text == "]") break;
            if (t.type != TokenType::Symbol || t.text != ",") throw SqlError("TYPE", "invalid vector separator");
        }
        if (lexer.next().type != TokenType::End) throw SqlError("TYPE", "extra data after vector array");
        return result;
    }

    static bool fast_vectors_enabled() {
        static const bool enabled = std::getenv("MVD_NO_FASTVEC") == nullptr;
        return enabled;
    }

    Vector vector(std::size_t reserve = 64) {
        if (token_.type == TokenType::String) {
            const auto s = take(TokenType::String, "expected vector literal");
            Lexer lexer(s);
            return vector_tokens(lexer, reserve);
        }
        if (token_.type == TokenType::Symbol && token_.text == "[" && fast_vectors_enabled()) {
            Vector fast;
            fast.reserve(reserve);
            if (lexer_.fast_vector(fast)) {
                advance();
                return fast;
            }
        }
        require_symbol("[");
        Vector result;
        do {
            result.push_back(coordinate(take(TokenType::Number, "expected vector coordinate")));
        } while (accept_symbol(","));
        require_symbol("]");
        return result;
    }

    Value literal(const Column& c, bool writing = true) {
        if (c.kind == Kind::Bigint) return take_integer();
        if (c.kind == Kind::Vector) {
            auto result = vector(std::min<std::size_t>(c.size, 256));
            if (result.size() != c.size) throw SqlError("DIMENSION", "vector dimension mismatch");
            return result;
        }
        auto s = take(TokenType::String, "expected quoted string");
        const auto length = unicode_length(s);
        if (writing && length > c.size) throw SqlError("LENGTH", "VARCHAR character length exceeded");
        return s;
    }

    Column column(std::string id) {
        if (accept_word("bigint")) return {std::move(id), Kind::Bigint, 0};
        Kind type;
        if (accept_word("varchar")) type = Kind::Varchar;
        else if (accept_word("vector")) type = Kind::Vector;
        else throw SqlError("UNSUPPORTED", "unsupported column type");
        require_symbol("(");
        const auto n = take_integer();
        require_symbol(")");
        constexpr auto local_size_limit = 16 * 1024 * 1024 - 1024;
        if (n < 1 || n > local_size_limit) throw SqlError("RANGE", "column length or dimension outside local limits");
        return {std::move(id), type, static_cast<std::uint32_t>(n)};
    }

    void create() {
        if (accept_word("vector")) {
            require_word("index");
            const auto idx = name();
            require_word("on");
            const auto table = name();
            require_symbol("(");
            const auto col = name();
            require_symbol(")");
            end();
            db_.create_index(table, idx, db_.schema(table).column(col));
            done();
            return;
        }
        require_word("table");
        Schema schema;
        schema.name = name();
        require_symbol("(");
        std::optional<std::string> primary;
        std::set<std::string> names;
        std::size_t vector_columns = 0;
        do {
            if (accept_word("primary")) {
                require_word("key");
                require_symbol("(");
                if (primary) throw SqlError("SCHEMA", "only one primary key is supported");
                primary = name();
                require_symbol(")");
            } else {
                auto c = column(name());
                if (!names.insert(c.name).second) throw SqlError("SCHEMA", "duplicate column");
                if (c.kind == Kind::Vector && ++vector_columns > 1)
                    throw SqlError("SCHEMA", "only one vector column is supported");
                if (accept_word("primary")) {
                    require_word("key");
                    if (primary) throw SqlError("SCHEMA", "only one primary key is supported");
                    primary = c.name;
                }
                schema.columns.push_back(std::move(c));
            }
        } while (accept_symbol(","));
        require_symbol(")");
        end();
        if (!primary) throw SqlError("SCHEMA", "a BIGINT primary key is required");
        schema.primary = schema.column(*primary);
        if (schema.columns[schema.primary].kind != Kind::Bigint)
            throw SqlError("SCHEMA", "primary key must be BIGINT");
        db_.create(std::move(schema));
        done();
    }

    void insert() {
        require_word("into");
        const auto table = name();
        const auto& s = db_.schema(table);
        std::vector<std::size_t> columns;
        if (accept_symbol("(")) {
            std::set<std::size_t> seen;
            do {
                const auto col = s.column(name());
                if (!seen.insert(col).second) throw SqlError("SCHEMA", "duplicate INSERT column");
                columns.push_back(col);
            } while (accept_symbol(","));
            require_symbol(")");
            if (columns.size() != s.columns.size()) throw SqlError("SCHEMA", "all columns must be supplied");
        } else {
            for (std::size_t i = 0; i < s.columns.size(); ++i) columns.push_back(i);
        }
        require_word("values");
        std::vector<Row> rows;
        do {
            require_symbol("(");
            Row row(s.columns.size());
            for (std::size_t i = 0; i < columns.size(); ++i) {
                if (i) require_symbol(",");
                const auto col = columns[i];
                row[col] = literal(s.columns[col]);
            }
            require_symbol(")");
            rows.push_back(std::move(row));
        } while (accept_symbol(","));
        end();
        changed(db_.insert(table, std::move(rows)));
    }

    void parse_filter(const Schema& s, std::vector<Filter>& filters, unsigned depth) {
        if (depth > 64) throw SqlError("RANGE", "WHERE nesting exceeds local limit");
        do {
            if (accept_symbol("(")) {
                parse_filter(s, filters, depth + 1);
                require_symbol(")");
            } else {
                const auto col = s.column(name());
                if (s.columns[col].kind == Kind::Vector)
                    throw SqlError("TYPE", "WHERE requires an ordinary column");
                Op op;
                if (accept_symbol("=")) op = Op::Equal;
                else if (accept_symbol("<")) op = Op::Less;
                else if (accept_symbol("<=")) op = Op::LessEqual;
                else if (accept_symbol(">")) op = Op::Greater;
                else if (accept_symbol(">=")) op = Op::GreaterEqual;
                else syntax("expected comparison operator");
                filters.push_back({col, op, literal(s.columns[col], false)});
            }
        } while (accept_word("and"));
    }

    std::vector<Filter> where(const Schema& s) {
        std::vector<Filter> filters;
        if (accept_word("where")) parse_filter(s, filters, 0);
        return filters;
    }

    void update() {
        const auto table = name();
        const auto& s = db_.schema(table);
        require_word("set");
        std::map<std::size_t, Value> assignments;
        do {
            const auto col = s.column(name());
            require_symbol("=");
            auto v = literal(s.columns[col]);
            if (!assignments.emplace(col, std::move(v)).second) throw SqlError("SCHEMA", "duplicate assignment");
        } while (accept_symbol(","));
        const auto filters = where(s);
        end();
        changed(db_.update(table, [&](const Row& row) { return matches(filters, row); },
                           assignments, primary_equality(s, filters)));
    }

    void erase() {
        require_word("from");
        const auto table = name();
        const auto& s = db_.schema(table);
        const auto filters = where(s);
        end();
        changed(db_.erase(table, [&](const Row& row) { return matches(filters, row); },
                          primary_equality(s, filters)));
    }

    RawExpr expression(bool projection) {
        if (projection && accept_symbol("*")) return {RawExpr::Form::Star, {}, {}, {}};
        if (accept_word("l2_distance")) {
            require_symbol("(");
            auto c = name();
            require_symbol(",");
            auto query = vector();
            require_symbol(")");
            auto alias = projection && accept_word("as") ? name() : std::string{};
            return {RawExpr::Form::Distance, std::move(c), std::move(query), std::move(alias)};
        }
        auto c = name();
        auto alias = projection && accept_word("as") ? name() : std::string{};
        return {RawExpr::Form::Column, std::move(c), {}, std::move(alias)};
    }

    std::vector<Order> ordering(const Schema& s, const std::vector<Expr>& projection) {
        std::vector<Order> order;
        if (!accept_word("order")) return order;
        require_word("by");
        do {
            auto raw = expression(false);
            std::optional<std::size_t> projected;
            if (raw.form == RawExpr::Form::Column) {
                for (std::size_t i = 0; i < projection.size(); ++i) {
                    if (projection[i].label == raw.name) {
                        if (projected) throw SqlError("SCHEMA", "ambiguous ORDER BY name");
                        projected = i;
                    }
                }
            }
            auto e = projected ? projection[*projected] : bind_expr(std::move(raw), s);
            if (!e.query && s.columns[e.column].kind == Kind::Vector)
                throw SqlError("TYPE", "ORDER BY requires a scalar key");
            const bool descending = accept_word("desc");
            if (!descending) accept_word("asc");
            order.push_back({std::move(e), projected, descending});
        } while (accept_symbol(","));
        return order;
    }

    void result_header(const std::vector<Expr>& projection) {
        std::vector<std::string> names;
        names.reserve(projection.size());
        for (const auto& e : projection) names.push_back(e.label);
        out_.columns(names);
    }

    void result_row(const Row& row) { out_.row(row); }

    void select() {
        std::vector<RawExpr> raw;
        do { raw.push_back(expression(true)); } while (accept_symbol(","));
        require_word("from");
        const auto& s = db_.schema(name());
        std::vector<Expr> projection;
        for (auto& e : raw) {
            if (e.form == RawExpr::Form::Star) {
                for (std::size_t i = 0; i < s.columns.size(); ++i)
                    projection.push_back({i, std::nullopt, s.columns[i].name});
            } else {
                projection.push_back(bind_expr(std::move(e), s));
            }
        }
        const auto filters = where(s);
        const auto order = ordering(s, projection);
        std::optional<std::uint64_t> limit;
        if (accept_word("limit")) {
            const auto n = take_integer();
            if (n < 0) throw SqlError("RANGE", "LIMIT must be nonnegative");
            limit = static_cast<std::uint64_t>(n);
        }
        end();

        const auto primary_key = primary_equality(s, filters);
        if (!primary_key && limit && *limit != 0 && order.size() == 1
            && !order[0].descending && order[0].expr.query) {
            const auto& key = order[0].expr;
            const auto equality = filters.size() == 1 && filters[0].op == Op::Equal
                ? std::optional<ScalarEquality>{{filters[0].column, filters[0].value}}
                : std::nullopt;
            VectorQueryColumns columns;
            columns.filter_wide_text = std::any_of(filters.begin(), filters.end(), [&](const Filter& filter) {
                return s.columns[filter.column].may_defer_text();
            });
            std::vector<bool> same_distance;
            same_distance.reserve(projection.size());
            for (const auto& e : projection) {
                const bool reuse = e.column == key.column && e.query == key.query;
                same_distance.push_back(reuse);
                columns.return_vector |= e.column == key.column && !reuse;
                columns.return_wide_text |= s.columns[e.column].may_defer_text();
            }

            std::uint64_t count = 0;
            Row values;
            values.reserve(projection.size());
            const auto emit = [&](const Row& row, double distance) {
                values.clear();
                for (std::size_t i = 0; i < projection.size(); ++i)
                    values.push_back(same_distance[i] ? Value(distance) : evaluate(projection[i], row));
                if (count == 0) result_header(projection);
                result_row(values);
                ++count;
                return true;
            };
            if (db_.scan_vector_index(s, key.column, *key.query, static_cast<std::size_t>(*limit),
                    approximate_, !filters.empty(), columns,
                    [&](const Row& row) { return matches(filters, row); }, emit, equality)) {
                if (count == 0) result_header(projection);
                out_.end(count);
                return;
            }
        }

        const auto better = [&](const ResultRow& a, const ResultRow& b) {
            for (std::size_t i = 0; i < order.size(); ++i) {
                const auto cmp = compare(a.keys[i], b.keys[i]);
                if (cmp != 0) return order[i].descending ? cmp > 0 : cmp < 0;
            }
            return a.primary < b.primary;
        };

        std::uint64_t emitted = 0;
        const bool stream = order.empty() || (order.size() == 1 && !order[0].descending
            && !order[0].expr.query && order[0].expr.column == s.primary);
        std::vector<ResultRow> sorted;
        std::unique_ptr<RowSorter> sorter;
        if (!stream && !limit) sorter = std::make_unique<RowSorter>(db_.directory(), better);
        if (stream) result_header(projection);
        if (!limit || *limit != 0) {
            const auto consume = [&](Row&& row) {
                if (!matches(filters, row)) return true;
                ResultRow result;
                result.primary = std::get<std::int64_t>(row[s.primary]);
                for (const auto& e : projection) result.values.push_back(evaluate(e, row));
                if (stream) {
                    result_row(result.values);
                    ++emitted;
                    return !limit || emitted < *limit;
                }
                for (const auto& key : order) {
                    result.keys.push_back(key.projected ? result.values[*key.projected] : evaluate(key.expr, row));
                }
                if (!limit) {
                    if (sorter) sorter->add(std::move(result));
                    else sorted.push_back(std::move(result));
                } else if (sorted.size() < *limit) {
                    sorted.push_back(std::move(result));
                    std::push_heap(sorted.begin(), sorted.end(), better);
                } else if (better(result, sorted.front())) {
                    std::pop_heap(sorted.begin(), sorted.end(), better);
                    sorted.back() = std::move(result);
                    std::push_heap(sorted.begin(), sorted.end(), better);
                }
                return true;
            };
            db_.scan(s, consume, primary_key);
        }
        if (sorter) {
            // Prepare (including intermediate merges) before the result header
            // is sent, so a spill failure cannot follow a RESULT line.
            sorter->prepare();
            result_header(projection);
            sorter->emit([&](const ResultRow& row) {
                result_row(row.values);
                ++emitted;
            });
        } else if (!stream) {
            std::sort(sorted.begin(), sorted.end(), better);
            result_header(projection);
            for (const auto& row : sorted) result_row(row.values);
            emitted = sorted.size();
        }
        out_.end(emitted);
    }

    Lexer lexer_;
    Token token_;
    Database& db_;
    ResultSink& out_;
    bool approximate_;
};

} // namespace

class TextSink final : public ResultSink {
public:
    explicit TextSink(std::ostream& output) : output_(output) {}

    void columns(const std::vector<std::string>& names) override {
        output_ << "RESULT";
        for (const auto& name : names) output_ << '\t' << escape_field(name);
        output_ << '\n';
    }

    void row(const Row& values) override {
        output_ << "ROW";
        for (const auto& value : values) output_ << '\t' << display(value);
        output_ << '\n';
    }

    void end(std::uint64_t rows) override { output_ << "END\t" << rows << '\n'; }
    void changed(std::uint64_t rows) override { output_ << "OK\t" << rows << '\n'; }
    void done() override { output_ << "OK\t0\n"; }

private:
    std::ostream& output_;
};

std::unique_ptr<ResultSink> make_text_sink(std::ostream& output) {
    return std::make_unique<TextSink>(output);
}

SqlSession::SqlSession(Database& database, ResultSink& sink, bool approximate)
    : database_(database), sink_(sink), approximate_(approximate) {}

void SqlSession::execute(std::string_view sql) { Parser(sql, database_, sink_, approximate_).run(); }

bool sql_has_content(std::string_view sql) { return Lexer(sql).next().type != TokenType::End; }

std::string escape_field(const std::string& value) {
    std::string result;
    for (char c : value) {
        switch (c) {
        case '\\': result += "\\\\"; break;
        case '\t': result += "\\t"; break;
        case '\r': result += "\\r"; break;
        case '\n': result += "\\n"; break;
        case '\0': result += "\\0"; break;
        default: result += c; break;
        }
    }
    return result;
}

} // namespace mvd
