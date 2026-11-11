#include "protocol.hpp"

#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <ostream>
#include <set>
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
std::size_t plain_string_end(const std::string& text, std::size_t at) {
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
    explicit Scanner(const std::string& text) : text_(text) {}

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

    std::string string() {
        expect('"');
        const auto begin = position_;
        position_ = plain_string_end(text_, position_);
        if (position_ < text_.size() && text_[position_] == '"') {
            ++position_;
            return text_.substr(begin, position_ - begin - 1);
        }
        std::string out(text_, begin, position_ - begin);
        for (;;) {
            if (position_ >= text_.size()) throw ParseError("unterminated JSON string");
            const unsigned char c = static_cast<unsigned char>(text_[position_++]);
            if (c == '"') return out;
            if (c == '\\') {
                if (position_ >= text_.size()) throw ParseError("unterminated escape");
                const char escape = text_[position_++];
                switch (escape) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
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
                    append_utf8(out, code);
                    break;
                }
                default: throw ParseError("invalid escape character");
                }
            } else if (c < 0x20) {
                throw ParseError("control character in JSON string");
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
    }

    // Validates and skips any JSON value; used for unknown fields and the id.
    void value() {
        skip_space();
        const char c = peek();
        if (c == '"') {
            (void)string();
        } else if (c == '{') {
            ++position_;
            skip_space();
            bool first = true;
            while (peek() != '}') {
                skip_space();
                if (!first) { expect(','); skip_space(); }
                first = false;
                (void)string();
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

    const std::string& text_;
    std::size_t position_ = 0;
};

void write_json_string(std::ostream& out, const std::string& value) {
    static const char hex[] = "0123456789abcdef";
    out.put('"');
    for (const unsigned char c : value) {
        switch (c) {
        case '"': out << "\\\""; break;
        case '\\': out << "\\\\"; break;
        case '\b': out << "\\b"; break;
        case '\f': out << "\\f"; break;
        case '\n': out << "\\n"; break;
        case '\r': out << "\\r"; break;
        case '\t': out << "\\t"; break;
        default:
            if (c < 0x20) {
                out << "\\u00" << hex[(c >> 4) & 0xf] << hex[c & 0xf];
            } else {
                out.put(static_cast<char>(c));
            }
            break;
        }
    }
    out.put('"');
}

template <class Number>
void write_number(std::ostream& out, Number value) {
    if (!std::isfinite(static_cast<double>(value)))
        throw std::runtime_error("non-finite number in JSON response");
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof buffer, value);
    if (result.ec != std::errc{}) throw std::runtime_error("cannot format JSON number");
    out.write(buffer, result.ptr - buffer);
}

void write_value(std::ostream& out, const Value& value) {
    if (const auto* number = std::get_if<std::int64_t>(&value)) {
        out << *number;
    } else if (const auto* text = std::get_if<std::string>(&value)) {
        write_json_string(out, *text);
    } else if (const auto* distance = std::get_if<double>(&value)) {
        write_number(out, *distance);
    } else {
        out.put('[');
        const auto& vector = std::get<Vector>(value);
        for (std::size_t i = 0; i < vector.size(); ++i) {
            if (i) out.put(',');
            write_number(out, vector[i]);
        }
        out.put(']');
    }
}

void finish_line(std::ostream& out) {
    out.put('\n');
    out.flush();
    if (!out) throw std::runtime_error("cannot write protocol output");
}

} // namespace

JsonSink::JsonSink(std::ostream& output, std::string id) : output_(output), id_(std::move(id)) {}

void JsonSink::begin() {
    if (started_) return;
    started_ = true;
    output_ << "{\"id\":";
    if (id_.empty()) output_ << "null";
    else output_ << id_;
    output_ << ",\"ok\":true";
}

void JsonSink::columns(const std::vector<std::string>& names) {
    begin();
    output_ << ",\"columns\":[";
    for (std::size_t i = 0; i < names.size(); ++i) {
        if (i) output_.put(',');
        write_json_string(output_, names[i]);
    }
    output_ << "],\"rows\":[";
    in_rows_ = true;
}

void JsonSink::row(const Row& values) {
    if (!in_rows_) throw std::logic_error("row() before columns()");
    if (!first_row_) output_.put(',');
    first_row_ = false;
    output_.put('[');
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i) output_.put(',');
        write_value(output_, values[i]);
    }
    output_.put(']');
}

void JsonSink::end(std::uint64_t) {
    if (!in_rows_) throw std::logic_error("end() before columns()");
    output_ << "]}";
    finish();
}

void JsonSink::changed(std::uint64_t rows) {
    begin();
    output_ << ",\"affected_rows\":" << rows << '}';
    finish();
}

void JsonSink::done() {
    begin();
    output_.put('}');
    finish();
}

void JsonSink::error(const std::string& code, const std::string& message) {
    if (started_) throw std::logic_error("error() after a success response started");
    output_ << "{\"id\":";
    if (id_.empty()) output_ << "null";
    else output_ << id_;
    output_ << ",\"ok\":false,\"error\":{\"code\":";
    write_json_string(output_, code);
    output_ << ",\"message\":";
    write_json_string(output_, message);
    output_ << "}}";
    started_ = true;
    finish_line(output_);
    finished_ = true;
}

void JsonSink::abandon() {
    if (!started_ || finished_) return;
    // No closing bytes and no newline: a partially sent success response must
    // stay incomplete so no client can mistake it for a valid result. Raising
    // the failure to the protocol loop is the caller's job.
    abandoned_ = true;
}

void JsonSink::finish() {
    finish_line(output_);
    finished_ = true;
}

bool parse_json_request(const std::string& line, JsonRequest& request, std::string& message) {
    try {
        Scanner scanner(line);
        scanner.skip_space();
        scanner.expect('{');
        std::set<std::string> seen;
        scanner.skip_space();
        bool first = true;
        while (scanner.peek() != '}') {
            if (!first) { scanner.expect(','); scanner.skip_space(); }
            first = false;
            const std::string key = scanner.string();
            if (!seen.insert(key).second) throw ParseError("duplicate JSON key: " + key);
            scanner.skip_space();
            scanner.expect(':');
            scanner.skip_space();
            if (key == "id") {
                const std::size_t start = scanner.position();
                scanner.value();
                request.id = line.substr(start, scanner.position() - start);
                request.has_id = true;
            } else if (key == "op" || key == "sql" || key == "search_mode") {
                if (scanner.peek() != '"') throw ParseError(key + " must be a JSON string");
                std::string value = scanner.string();
                if (key == "op") {
                    request.op = std::move(value);
                    request.has_op = true;
                } else if (key == "sql") {
                    request.sql = std::move(value);
                    request.has_sql = true;
                } else {
                    request.search_mode = std::move(value);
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
    std::string line;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        JsonRequest request;
        std::string message;
        if (!parse_json_request(line, request, message)) {
            JsonSink rejected(output, "null");
            rejected.error("PROTOCOL", message);
            continue;
        }
        if (!request.has_id) {
            JsonSink rejected(output, "null");
            rejected.error("PROTOCOL", "missing request id");
            continue;
        }
        if (!request.has_op) {
            JsonSink rejected(output, request.id);
            rejected.error("PROTOCOL", "missing request op");
            continue;
        }
        if (request.op == "shutdown") {
            try {
                database.close();
            } catch (const std::exception& error) {
                diagnostics << "minivectordb: shutdown failed: " << error.what() << '\n';
                JsonSink failed(output, request.id);
                failed.error("IO", error.what());
                return 1;
            }
            JsonSink closed(output, request.id);
            closed.done();
            return 0;
        }
        if (request.op != "execute") {
            JsonSink rejected(output, request.id);
            rejected.error("UNSUPPORTED_OP", "unsupported op: " + request.op);
            continue;
        }
        if (!request.has_sql) {
            JsonSink rejected(output, request.id);
            rejected.error("PROTOCOL", "missing sql field");
            continue;
        }
        if (request.search_mode != "exact" && request.search_mode != "ann") {
            JsonSink rejected(output, request.id);
            rejected.error("INVALID_SEARCH_MODE", "search_mode must be exact or ann");
            continue;
        }
        JsonSink sink(output, request.id);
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