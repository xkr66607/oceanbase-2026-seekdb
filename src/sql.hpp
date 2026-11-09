#pragma once

#include "db.hpp"

#include <iosfwd>

namespace mvd {

class SqlSession {
public:
    SqlSession(Database& database, std::ostream& output, bool approximate);
    void execute(const std::string& sql);

private:
    Database& database_;
    std::ostream& output_;
    bool approximate_;
};

bool sql_has_content(const std::string& sql);
std::string escape_field(const std::string& value);

} // namespace mvd
