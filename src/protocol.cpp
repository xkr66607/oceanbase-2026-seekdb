#include "protocol.hpp"

#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string_view>

#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#endif

namespace mvd {
namespace {

class ParseError : public std::runtime_error {
public:
    explicit ParseError(const std::string& message) : std::runtime_error(message) {}
};

unsigned hex_value(char c) {
    if (c >= '0' && c <= '9') return static_cast<unsigned>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<unsigned>(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return static_cast<unsigned>(c - 'A' + 10);
    throw ParseError("invalid \\u escape");
}

void append_utf8(std::string& out, unsigned code) {
    if (code < 0x80) {
        out.push_back(static_cast<char>(code));
    } else if (code < 0x800) {
        out.push_back(static_cast<char>(0xc0 | (code >> 6)));
        out.push_back(static_cast<char>(0x80 | (code & 0x3f)));
    } else if (code < 0x10000) {
        out.push_back(static_cast<char>(0xe0 | (code >> 12)));
        out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | (code & 0x3f)));
    } else {
        out.push_back(static_cast<char>(0xf0 | (code >> 18)));
        out.push_back(static_cast<char>(0x80 | ((code >> 12) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | (code & 0x3f)));
    }
}

// Find the first byte that needs JSON string handling. Loads never cross
// the supplied end, and the ordinary scanner still validates escaped tails.
std::size_t plain_string_end(std::string_view text, std::size_t at) {
#if defined(__x86_64__) || defined(_M_X64)
    const auto quote = _mm_set1_epi8('"');
    const auto escape = _mm_set1_epi8('\\');
    const auto max_control = _mm_set1_epi8(0x1f);
    while (text.size() - at >= 16) {
        const auto block = _mm_loadu_si128(reinterpret_cast<const __m128i*>(text.data() + at));
        const auto controls = _mm_cmpeq_epi8(_mm_min_epu8(block, max_control), block);
        const auto special = _mm_or_si128(controls, _mm_or_si128(_mm_cmpeq_epi8(block, quote),
                                                               _mm_cmpeq_epi8(block, escape)));
        if (_mm_movemask_epi8(special)) break;
        at += 16;
    }
#endif
    while (at < text.size()) {
        const auto byte = static_cast<unsigned char>(text[at]);
        if (byte < 0x20 || byte == '"' || byte == '\\') break;
        ++at;
    }
    return at;
}

class Scanner {
public:
    explicit Scanner(std::string_view text) : text_(text) {}

    std::size_t position() const { return position_; }
    bool at_end() const { return position_ >= text_.size(); }

    void skip_space() {
        while (position_ < text_.size()) {
            const char c = text_[position_];
            if (c != ' ' && c != '\t' && c != '\n' && c != '\r') break;
            ++position_;
        }
    }

    char peek() const {
        if (position_ >= text_.size()) throw ParseError("unexpected end of JSON");
        return text_[position_];
    }

    void expect(char c) {
        if (peek() != c) throw ParseError(std::string("expected '") + c + "'");
        ++position_;
    }

    // Returns a view of the string's bytes, pointing into the source unless the
    // string contains an escape, in which case the decoded bytes are appended to
    // `scratch` and `escaped` is set. The escaped case is rare enough that one
    // reusable buffer per field is cheaper than a per-string allocation.
    std::string_view string(std::string& scratch, bool& escaped) {
        escaped = false;
        expect('"');
        const auto begin = position_;
        position_ = plain_string_end(text_, position_);
        if (position_ < text_.size() && text_[position_] == '"') {
            ++position_;
            return text_.substr(begin, position_ - begin - 1);
        }
        escaped = true;
        scratch.assign(text_.data() + begin, position_ - begin);
        for (;;) {
            if (position_ >= text_.size()) throw ParseError("unterminated JSON string");
            const unsigned char c = static_cast<unsigned char>(text_[position_++]);
            if (c == '"') return scratch;
            if (c == '\\') {
                if (position_ >= text_.size()) throw ParseError("unterminated escape");
                const char escape = text_[position_++];
                switch (escape) {
                case '"': scratch.push_back('"'); break;
                case '\\': scratch.push_back('\\'); break;
                case '/': scratch.push_back('/'); break;
                case 'b': scratch.push_back('\b'); break;
                case 'f': scratch.push_back('\f'); break;
                case 'n': scratch.push_back('\n'); break;
                case 'r': scratch.push_back('\r'); break;
                case 't': scratch.push_back('\t'); break;
                case 'u': {
                    unsigned code = 0;
                    for (unsigned i = 0; i < 4; ++i) {
                        if (position_ >= text_.size()) throw ParseError("truncated \\u escape");
                        code = (code << 4) | hex_value(text_[position_++]);
                    }
                    if (code >= 0xd800 && code <= 0xdbff) {
                        if (position_ + 1 >= text_.size() || text_[position_] != '\\'
                            || text_[position_ + 1] != 'u')
                            throw ParseError("missing low surrogate");
                        position_ += 2;
                        unsigned low = 0;
                        for (unsigned i = 0; i < 4; ++i) {
                            if (position_ >= text_.size()) throw ParseError("truncated \\u escape");
                            low = (low << 4) | hex_value(text_[position_++]);
                        }
                        if (low < 0xdc00 || low > 0xdfff) throw ParseError("invalid low surrogate");
                        code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
                    } else if (code >= 0xdc00 && code <= 0xdfff) {
                        throw ParseError("unexpected low surrogate");
                    }
                    append_utf8(scratch, code);
                    break;
                }
                default: throw ParseError("invalid escape character");
                }
            } else if (c < 0x20) {
                throw ParseError("control character in JSON string");
            } else {
                scratch.push_back(static_cast<char>(c));
            }
        }
    }

    // Validates and skips any JSON value; used for unknown fields.
    void value() {
        skip_space();
        const char c = peek();
        if (c == '"') {
            std::string scratch;
            bool escaped = false;
            (void)string(scratch, escaped);
        } else if (c == '{') {
            ++position_;
            skip_space();
            bool first = true;
            while (peek() != '}') {
                skip_space();
                if (!first) { expect(','); skip_space(); }
                first = false;
                std::string scratch;
                bool escaped = false;
                (void)string(scratch, escaped);
                skip_space();
                expect(':');
                value();
                skip_space();
            }
            expect('}');
        } else if (c == '[') {
            ++position_;
            skip_space();
            bool first = true;
            while (peek() != ']') {
                skip_space();
                if (!first) { expect(','); skip_space(); }
                first = false;
                value();
                skip_space();
            }
            expect(']');
        } else if (text_.compare(position_, 4, "true") == 0) {
            position_ += 4;
        } else if (text_.compare(position_, 5, "false") == 0) {
            position_ += 5;
        } else if (text_.compare(position_, 4, "null") == 0) {
            position_ += 4;
        } else {
            number();
        }
    }

private:
    void number() {
        const std::size_t start = position_;
        if (position_ < text_.size() && text_[position_] == '-') ++position_;
        if (position_ >= text_.size()) throw ParseError("truncated JSON number");
        if (text_[position_] == '0') {
            ++position_;
        } else if (text_[position_] >= '1' && text_[position_] <= '9') {
            while (position_ < text_.size() && text_[position_] >= '0' && text_[position_] <= '9')
                ++position_;
        } else {
            throw ParseError("invalid JSON number");
        }
        if (position_ < text_.size() && text_[position_] == '.') {
            ++position_;
            if (position_ >= text_.size() || text_[position_] < '0' || text_[position_] > '9')
                throw ParseError("invalid JSON fraction");
            while (position_ < text_.size() && text_[position_] >= '0' && text_[position_] <= '9')
                ++position_;
        }
        if (position_ < text_.size() && (text_[position_] == 'e' || text_[position_] == 'E')) {
            ++position_;
            if (position_ < text_.size() && (text_[position_] == '+' || text_[position_] == '-'))
                ++position_;
            if (position_ >= text_.size() || text_[position_] < '0' || text_[position_] > '9')
                throw ParseError("invalid JSON exponent");
            while (position_ < text_.size() && text_[position_] >= '0' && text_[position_] <= '9')
                ++position_;
        }
        if (position_ == start) throw ParseError("invalid JSON value");
    }

    std::string_view text_;
    std::size_t position_ = 0;
};

void write_json_string(std::string& out, const std::string& value) {
    static const char hex[] = "0123456789abcdef";
    out.push_back('"');
    for (const unsigned char c : value) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                out += "\\u00";
                out.push_back(hex[(c >> 4) & 0xf]);
                out.push_back(hex[c & 0xf]);
            } else {
                out.push_back(static_cast<char>(c));
            }
            break;
        }
    }
    out.push_back('"');
}

// One to_chars call covers integers and doubles alike; operator<< on an integer
// goes through the locale-aware num_put path and is far more expensive than the
// rest of a small result row.
template <class Number>
void write_number(std::string& out, Number value) {
    if (!std::isfinite(static_cast<double>(value)))
        throw std::runtime_error("non-finite number in JSON response");
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof buffer, value);
    if (result.ec != std::errc{}) throw std::runtime_error("cannot format JSON number");
    out.append(buffer, static_cast<std::size_t>(result.ptr - buffer));
}

void write_value(std::string& out, const Value& value) {
    if (const auto* number = std::get_if<std::int64_t>(&value)) {
        write_number(out, *number);
    } else if (const auto* text = std::get_if<std::string>(&value)) {
        write_json_string(out, *text);
    } else if (const auto* distance = std::get_if<double>(&value)) {
        write_number(out, *distance);
    } else {
        out.push_back('[');
        const auto& vector = std::get<Vector>(value);
        for (std::size_t i = 0; i < vector.size(); ++i) {
            if (i) out.push_back(',');
            write_number(out, vector[i]);
        }
        out.push_back(']');
    }
}

// Responses larger than this are handed to the stream in pieces so peak memory
// stays bounded for wide result sets.
constexpr std::size_t emit_threshold = 64 * 1024;

} // namespace

JsonSink::JsonSink(std::ostream& output, std::string id) : output_(output), id_(std::move(id)) {}

void JsonSink::reset(std::string id) {
    id_ = std::move(id);
    out_.clear();
    started_ = false;
    finished_ = false;
    abandoned_ = false;
    in_rows_ = false;
    first_row_ = true;
}

void JsonSink::emit(bool flush_terminator) {
    if (flush_terminator) out_.push_back('\n');
    output_.write(out_.data(), static_cast<std::streamsize>(out_.size()));
    out_.clear();
    output_.flush();
    if (!output_) throw std::runtime_error("cannot write protocol output");
}

void JsonSink::trim() {
    if (out_.size() >= emit_threshold) emit(false);
}

void JsonSink::begin() {
    if (started_) return;
    started_ = true;
    out_ += "{\"id\":";
    if (id_.empty()) out_ += "null";
    else out_ += id_;
    out_ += ",\"ok\":true";
}

void JsonSink::columns(const std::vector<std::string>& names) {
    begin();
    out_ += ",\"columns\":[";
    for (std::size_t i = 0; i < names.size(); ++i) {
        if (i) out_.push_back(',');
        write_json_string(out_, names[i]);
    }
    out_ += "],\"rows\":[";
    in_rows_ = true;
    trim();
}

void JsonSink::row(const Row& values) {
    if (!in_rows_) throw std::logic_error("row() before columns()");
    if (!first_row_) out_.push_back(',');
    first_row_ = false;
    out_.push_back('[');
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i) out_.push_back(',');
        write_value(out_, values[i]);
    }
    out_.push_back(']');
    trim();
}

void JsonSink::end(std::uint64_t) {
    if (!in_rows_) throw std::logic_error("end() before columns()");
    out_ += "]}";
    finish();
}

void JsonSink::changed(std::uint64_t rows) {
    begin();
    out_ += ",\"affected_rows\":";
    write_number(out_, rows);
    out_.push_back('}');
    finish();
}

void JsonSink::done() {
    begin();
    out_.push_back('}');
    finish();
}

void JsonSink::error(const std::string& code, const std::string& message) {
    if (started_) throw std::logic_error("error() after a success response started");
    out_ += "{\"id\":";
    if (id_.empty()) out_ += "null";
    else out_ += id_;
    out_ += ",\"ok\":false,\"error\":{\"code\":";
    write_json_string(out_, code);
    out_ += ",\"message\":";
    write_json_string(out_, message);
    out_ += "}}";
    started_ = true;
    emit(true);
    finished_ = true;
}

void JsonSink::abandon() {
    if (!started_ || finished_) return;
    // No closing bytes and no newline: a partially sent success response must
    // stay incomplete so no client can mistake it for a valid result. Raising
    // the failure to the protocol loop is the caller's job.
    emit(false);
    abandoned_ = true;
}

void JsonSink::finish() {
    emit(true);
    finished_ = true;
}

namespace {

// Small enough that a query-heavy run does not pay for it in peak memory, and
// grown on demand for the much longer bulk-INSERT lines.
constexpr std::size_t line_buffer = 64 * 1024;

} // namespace

LineReader::LineReader(std::istream& input) : input_(input), buffer_(line_buffer, '\0') {}

bool LineReader::next(std::string_view& line) {
    for (;;) {
        if (cursor_ < filled_) {
            const char* const start = buffer_.data() + cursor_;
            const auto remaining = filled_ - cursor_;
            if (const void* found = std::memchr(start, '\n', remaining)) {
                const auto length = static_cast<std::size_t>(static_cast<const char*>(found) - start);
                cursor_ += length + 1;
                line = {start, length};
                return true;
            }
        }
        if (ended_) return false;
        if (filled_ == buffer_.size()) {
            // Only now is the buffer genuinely full: either slide the unfinished
            // line to the front, or grow if the line alone fills the buffer.
            // Compacting on every refill instead would move the tail of a long
            // line once per chunk, which is quadratic in the line length.
            if (cursor_ > 0) {
                const std::size_t keep = filled_ - cursor_;
                std::memmove(buffer_.data(), buffer_.data() + cursor_, keep);
                cursor_ = 0;
                filled_ = keep;
            } else {
                buffer_.resize(buffer_.size() * 2);
            }
        }
        // Block for the first byte, then take only what the stream already has
        // buffered. sgetn() on its own asks for the whole buffer and would wait
        // for a request that only arrives after this response is sent.
        auto* const stream = input_.rdbuf();
        if (stream->sgetc() == std::char_traits<char>::eof()) {
            ended_ = true;
            if (filled_ == 0) return false;
            // A final line without a terminator is still a line.
            line = {buffer_.data(), filled_};
            cursor_ = filled_;
            return true;
        }
        const auto space = buffer_.size() - filled_;
        const auto available = stream->in_avail() > 0
            ? static_cast<std::size_t>(stream->in_avail()) : std::size_t{1};
        const auto got = stream->sgetn(buffer_.data() + filled_, static_cast<std::streamsize>(
            available < space ? available : space));
        if (got <= 0) {
            ended_ = true;
            if (filled_ == 0) return false;
            line = {buffer_.data(), filled_};
            cursor_ = filled_;
            return true;
        }
        filled_ += static_cast<std::size_t>(got);
    }
}

bool parse_json_request(std::string_view line, JsonRequest& request, std::string& message) {
    try {
        Scanner scanner(line);
        std::string scratch;
        scanner.skip_space();
        scanner.expect('{');
        // Keys are short, so these stay inside their small-string buffers.
        std::array<std::string, 8> seen;
        std::size_t seen_count = 0;
        scanner.skip_space();
        bool first = true;
        while (scanner.peek() != '}') {
            if (!first) { scanner.expect(','); scanner.skip_space(); }
            first = false;
            bool escaped = false;
            const std::string_view key = scanner.string(scratch, escaped);
            for (std::size_t i = 0; i < seen_count; ++i) {
                if (seen[i] == key) throw ParseError("duplicate JSON key: " + std::string(key));
            }
            if (seen_count < seen.size()) seen[seen_count++].assign(key.data(), key.size());
            scanner.skip_space();
            scanner.expect(':');
            scanner.skip_space();
            if (key == "id") {
                const std::size_t start = scanner.position();
                scanner.value();
                request.id.assign(line.data() + start, scanner.position() - start);
                request.has_id = true;
            } else if (key == "op" || key == "sql" || key == "search_mode") {
                if (scanner.peek() != '"') throw ParseError(std::string(key) + " must be a JSON string");
                scratch.clear();
                escaped = false;
                std::string_view value = scanner.string(scratch, escaped);
                if (escaped) {
                    // Decoded text lives in `scratch`, so give the field its own
                    // storage before the next key reuses the buffer.
                    std::string& owner = key == "op" ? request.op_text
                        : (key == "sql" ? request.sql_text : request.mode_text);
                    owner.assign(value.data(), value.size());
                    value = owner;
                }
                if (key == "op") {
                    request.op = value;
                    request.has_op = true;
                } else if (key == "sql") {
                    request.sql = value;
                    request.has_sql = true;
                } else {
                    request.search_mode = value;
                }
            } else {
                scanner.value();
            }
            scanner.skip_space();
        }
        scanner.expect('}');
        scanner.skip_space();
        if (!scanner.at_end()) throw ParseError("trailing characters after JSON object");
        return true;
    } catch (const ParseError& error) {
        message = error.what();
        return false;
    }
}

namespace {

// Returns true when the failure was reported as a complete error object and the
// session can serve the next request. Returns false when a success response had
// already started streaming: stdout is intentionally left with a truncated JSON
// line, so the whole session must terminate with a non-zero exit code.
bool reject_statement(JsonSink& sink, std::ostream& diagnostics, const std::string& code,
                      const std::string& message) {
    if (!sink.started()) {
        sink.error(code, message);
        return true;
    }
    if (sink.finished()) {
        diagnostics << "minivectordb: " << code << ": " << message
                    << " (failure after the response completed; continuing)\n";
        return true;
    }
    sink.abandon();
    diagnostics << "minivectordb: " << code << ": " << message
                << " (failure after the success response started; aborting session)\n";
    return false;
}

} // namespace

int run_json_protocol(Database& database, std::istream& input, std::ostream& output,
                      std::ostream& diagnostics) {
    LineReader reader(input);
    // One sink for the whole session: it keeps its assembled-response buffer, so
    // only the first response allocates.
    JsonSink sink(output, {});
    std::string_view line;
    while (reader.next(line)) {
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        if (line.empty()) continue;
        JsonRequest request;
        std::string message;
        if (!parse_json_request(line, request, message)) {
            sink.reset("null");
            sink.error("PROTOCOL", message);
            continue;
        }
        if (!request.has_id) {
            sink.reset("null");
            sink.error("PROTOCOL", "missing request id");
            continue;
        }
        if (!request.has_op) {
            sink.reset(request.id);
            sink.error("PROTOCOL", "missing request op");
            continue;
        }
        if (request.op == "shutdown") {
            try {
                database.close();
            } catch (const std::exception& error) {
                diagnostics << "minivectordb: shutdown failed: " << error.what() << '\n';
                sink.reset(request.id);
                sink.error("IO", error.what());
                return 1;
            }
            sink.reset(request.id);
            sink.done();
            return 0;
        }
        if (request.op != "execute") {
            sink.reset(request.id);
            sink.error("UNSUPPORTED_OP", "unsupported op: " + std::string(request.op));
            continue;
        }
        if (!request.has_sql) {
            sink.reset(request.id);
            sink.error("PROTOCOL", "missing sql field");
            continue;
        }
        if (request.search_mode != "exact" && request.search_mode != "ann") {
            sink.reset(request.id);
            sink.error("INVALID_SEARCH_MODE", "search_mode must be exact or ann");
            continue;
        }
        sink.reset(request.id);
        try {
            SqlSession session(database, sink, request.search_mode == "ann");
            session.execute(request.sql);
            if (!sink.finished()) sink.done();
        } catch (const SqlError& error) {
            if (!reject_statement(sink, diagnostics, error.code, error.what())) return 1;
        } catch (const std::exception& error) {
            if (!reject_statement(sink, diagnostics, "INTERNAL", error.what())) return 1;
        }
    }
    try {
        database.close();
    } catch (const std::exception& error) {
        diagnostics << "minivectordb: close failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}

} // namespace mvd