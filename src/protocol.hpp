#pragma once

#include "sql.hpp"

#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

namespace mvd {

// Serializes one statement's typed result as a single JSON object line. The
// engine reports values through ResultSink, so the adapter never re-parses the
// legacy RESULT/ROW/END text and never buffers a whole result set: rows are
// written to the stream as they are produced.
class JsonSink final : public ResultSink {
public:
    JsonSink(std::ostream& output, std::string id);

    void columns(const std::vector<std::string>& names) override;
    void row(const Row& values) override;
    void end(std::uint64_t rows) override;
    void changed(std::uint64_t rows) override;
    void done() override;

    // Failure before any success byte: emits {"id":..,"ok":false,"error":..}.
    void error(const std::string& code, const std::string& message);
    // Failure after the success response started but before it finished: leaves
    // the partial line untouched on purpose. Adding "]}" or a newline here would
    // turn a truncated result into a well-formed success response, so the caller
    // must abort the session instead.
    void abandon();

    bool started() const { return started_; }
    bool finished() const { return finished_; }
    bool abandoned() const { return abandoned_; }

private:
    void begin();
    void finish();

    std::ostream& output_;
    std::string id_;
    bool started_ = false;
    bool finished_ = false;
    bool abandoned_ = false;
    bool in_rows_ = false;
    bool first_row_ = true;
};

struct JsonRequest {
    std::string id; // raw request JSON text, preserves the original JSON type
    bool has_id = false;
    bool has_op = false;
    std::string op;
    bool has_sql = false;
    std::string sql;
    std::string search_mode = "exact";
};

// Parses one physical line as a UTF-8 JSON object. The id value is kept as raw
// JSON text so integers, strings, and numbers beyond 2^53 round-trip exactly.
bool parse_json_request(const std::string& line, JsonRequest& request, std::string& message);

// Serves the official JSONL protocol until shutdown or EOF and returns the
// process exit code. stdout carries only protocol messages; diagnostics go to
// the separate stream.
int run_json_protocol(Database& database, std::istream& input, std::ostream& output,
                      std::ostream& diagnostics);

} // namespace mvd