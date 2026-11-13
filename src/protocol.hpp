#pragma once

#include "sql.hpp"

#include <cstdint>
#include <iosfwd>
#include <string>
#include <string_view>
#include <vector>

namespace mvd {

// Serializes one statement's typed result as a single JSON object line. The
// engine reports values through ResultSink, so the adapter never re-parses the
// legacy RESULT/ROW/END text and never buffers a whole result set: rows are
// written to the stream as they are produced.
class JsonSink final : public ResultSink {
public:
    JsonSink(std::ostream& output, std::string id);

    // Re-arms the sink for another request while keeping the assembled-response
    // buffer, so a run of requests does not allocate once per response.
    void reset(std::string id);

    void columns(const std::vector<std::string>& names) override;
    void row(const Row& values) override;
    void end(std::uint64_t rows) override;
    void changed(std::uint64_t rows) override;
    void done() override;

    // Failure before any success byte: emits {"id":..,"ok":false,"error":..}.
    void error(const std::string& code, const std::string& message);
    // Failure after the success response started but before it finished: flushes
    // the bytes accumulated so far and deliberately leaves the line unterminated.
    // Adding "]}" or a newline here would turn a truncated result into a
    // well-formed success response, so the caller must abort the session instead.
    void abandon();

    bool started() const { return started_; }
    bool finished() const { return finished_; }
    bool abandoned() const { return abandoned_; }

private:
    void begin();
    void finish();
    // Response bytes are assembled in one buffer and handed to the stream in
    // large writes. Formatting value by value straight into std::ostream pays a
    // sentry, a virtual put() and a locale-aware integer conversion per field,
    // which is a measurable share of a short TopK response.
    void emit(bool flush_terminator);
    void trim();

    std::ostream& output_;
    std::string id_;
    std::string out_;
    bool started_ = false;
    bool finished_ = false;
    bool abandoned_ = false;
    bool in_rows_ = false;
    bool first_row_ = true;
};

// One parsed request line. `sql`, `op` and `search_mode` point either into the
// line the reader returned or into the field's own decoding buffer, and stay
// valid until the request is destroyed. Keeping the common unescaped case as a
// view is what stops the 100 KB SQL text of a bulk INSERT from being copied.
struct JsonRequest {
    std::string id; // raw request JSON text, preserves the original JSON type
    bool has_id = false;
    bool has_op = false;
    std::string_view op;
    bool has_sql = false;
    std::string_view sql;
    std::string_view search_mode = "exact";
    // Backing storage, only filled when that field's JSON form has escapes.
    std::string op_text;
    std::string sql_text;
    std::string mode_text;
};

// Splits a byte stream into physical lines without copying them: the whole
// request stays in one reusable buffer, and only a line that straddles a refill
// boundary is moved. std::getline would instead push every byte through
// streambuf::sbumpc and then copy the line, which is measurable at the tens of
// megabytes of SQL that one benchmark run sends.
class LineReader {
public:
    explicit LineReader(std::istream& input);

    // Stores the next line, without its terminator, in `line` and returns true;
    // returns false at end of input. The view is invalidated by the following
    // next() call, and is empty for an empty line.
    bool next(std::string_view& line);

private:
    std::istream& input_;
    std::string buffer_;
    std::size_t cursor_ = 0;
    std::size_t filled_ = 0;
    bool ended_ = false;
};

// Parses one physical line as a UTF-8 JSON object. The id value is kept as raw
// JSON text so integers, strings, and numbers beyond 2^53 round-trip exactly.
bool parse_json_request(std::string_view line, JsonRequest& request, std::string& message);

// Serves the official JSONL protocol until shutdown or EOF and returns the
// process exit code. stdout carries only protocol messages; diagnostics go to
// the separate stream.
int run_json_protocol(Database& database, std::istream& input, std::ostream& output,
                      std::ostream& diagnostics);

} // namespace mvd