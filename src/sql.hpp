#pragma once

#include "db.hpp"

#include <iosfwd>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace mvd {

// Receives typed statement results. The SQL parser never formats protocol text
// itself: TextSink keeps the legacy RESULT/ROW/END output for local tools and
// the JSONL adapter (protocol.cpp) serializes the same values as JSON.
class ResultSink {
public:
    virtual ~ResultSink() = default;
    // Query result: column labels first (also for empty results), then rows,
    // then end(). columns() must be called before the first row().
    virtual void columns(const std::vector<std::string>& names) = 0;
    virtual void row(const Row& values) = 0;
    virtual void end(std::uint64_t rows) = 0;
    // INSERT/UPDATE/DELETE report the number of affected rows.
    virtual void changed(std::uint64_t rows) = 0;
    // DDL and transaction control statements without a row count.
    virtual void done() = 0;
};

class SqlSession {
public:
    SqlSession(Database& database, ResultSink& sink, bool approximate);
    // The parser and the lexer both work on views over this text, so the caller
    // keeps it alive for the duration of the call.
    void execute(std::string_view sql);
    void set_approximate(bool approximate) { approximate_ = approximate; }

private:
    Database& database_;
    ResultSink& sink_;
    bool approximate_;
};

std::unique_ptr<ResultSink> make_text_sink(std::ostream& output);

bool sql_has_content(std::string_view sql);
std::string escape_field(const std::string& value);

} // namespace mvd