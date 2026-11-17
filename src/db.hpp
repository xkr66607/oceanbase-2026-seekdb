#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace mvd {

class SqlError : public std::runtime_error {
public:
    SqlError(std::string code, std::string message)
        : std::runtime_error(std::move(message)), code(std::move(code)) {}
    std::string code;
};

enum class Kind : std::uint8_t { Bigint = 1, Varchar, Vector };
using Vector = std::vector<float>;
// Borrowed vector bytes are confined to an index that pins its journal mapping.
struct JournalVector { std::string_view bytes; bool half; };
using Value = std::variant<std::int64_t, std::string, Vector, double, JournalVector>;
using Row = std::vector<Value>;

struct Column {
    std::string name;
    Kind kind;
    std::uint32_t size = 0;

    static constexpr std::size_t wide_text_bytes = 1024;
    // A UTF-8 code point can occupy up to four bytes.
    bool may_defer_text() const { return kind == Kind::Varchar && size >= wide_text_bytes / 4; }
};

struct Schema {
    std::string name;
    std::vector<Column> columns;
    std::size_t primary = 0;
    std::string vector_index;

    std::size_t column(const std::string& name) const;
};

struct ScalarEquality { std::size_t column; const Value& value; };
struct VectorQueryColumns {
    bool return_vector = false;
    bool return_wide_text = false;
    bool filter_wide_text = false;
};
using Predicate = std::function<bool(const Row&)>;
using Visitor = std::function<bool(Row&&)>;
using IndexVisitor = std::function<bool(const Row&, double)>;

class Database {
public:
    explicit Database(const std::filesystem::path& directory);
    ~Database();
    Database(const Database&) = delete;
    Database& operator=(const Database&) = delete;

    const Schema& schema(const std::string& name) const;
    void create(Schema schema);
    void create_index(const std::string& table, const std::string& index, std::size_t column);
    std::uint64_t insert(const std::string& table, std::vector<Row> rows);
    std::uint64_t update(const std::string& table, const Predicate& predicate,
                         const std::map<std::size_t, Value>& assignments,
                         std::optional<std::int64_t> primary_key);
    std::uint64_t erase(const std::string& table, const Predicate& predicate,
                        std::optional<std::int64_t> primary_key);
    void scan(const Schema& schema, const Visitor& visit, std::optional<std::int64_t> primary_key);
    const std::filesystem::path& directory() const;
    bool scan_vector_index(const Schema& schema, std::size_t column, const Vector& query,
                           std::size_t limit, bool approximate, bool filtered,
                           VectorQueryColumns columns,
                           const Predicate& filter, const IndexVisitor& visit,
                           const std::optional<ScalarEquality>& equality);
    void begin();
    void commit();
    void rollback();
    void close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace mvd
