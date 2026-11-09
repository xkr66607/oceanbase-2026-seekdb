#include "sql.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <ostream>
#include <set>
#include <string_view>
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

class Parser {
public:
    Parser(std::string_view sql, Database& db, std::ostream& out, bool approximate)
        : lexer_(sql), token_(lexer_.next()), db_(db), out_(out), approximate_(approximate) {}

    void run() {
        if (token_.type == TokenType::End) return;
        if (accept_symbol(";")) { end(); return; }
        if (accept_word("create")) create();
        else if (accept_word("insert")) insert();
        else if (accept_word("update")) update();
        else if (accept_word("delete")) erase();
        else if (accept_word("select")) select();
        else if (accept_word("begin")) { end(); db_.begin(); ok(0); }
        else if (accept_word("commit")) { end(); db_.commit(); ok(0); }
        else if (accept_word("rollback")) { end(); db_.rollback(); ok(0); }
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

    void ok(std::uint64_t n) { out_ << "OK\t" << n << '\n'; }

    static Vector vector_tokens(Lexer& lexer) {
        auto t = lexer.next();
        if (t.type != TokenType::Symbol || t.text != "[") throw SqlError("TYPE", "expected a vector array");
        Vector result;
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

    Vector vector() {
        if (token_.type == TokenType::String) {
            const auto s = take(TokenType::String, "expected vector literal");
            Lexer lexer(s);
            return vector_tokens(lexer);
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
            auto result = vector();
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
            ok(0);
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
        ok(0);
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
        ok(db_.insert(table, std::move(rows)));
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
        ok(db_.update(table, [&](const Row& row) { return matches(filters, row); }, assignments));
    }

    void erase() {
        require_word("from");
        const auto table = name();
        const auto filters = where(db_.schema(table));
        end();
        ok(db_.erase(table, [&](const Row& row) { return matches(filters, row); }));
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
        out_ << "RESULT";
        for (const auto& e : projection) out_ << '\t' << escape_field(e.label);
        out_ << '\n';
    }

    void result_row(const Row& row) {
        out_ << "ROW";
        for (const auto& v : row) out_ << '\t' << display(v);
        out_ << '\n';
    }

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
                    sorted.push_back(std::move(result));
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
            const bool use_index = limit && order.size() == 1
                && !order[0].descending && order[0].expr.query;
            if (!use_index || !db_.scan_vector_index(s, order[0].expr.column, *order[0].expr.query,
                    static_cast<std::size_t>(*limit), approximate_, !filters.empty(),
                    [&](const Row& row) { return matches(filters, row); }, consume)) {
                db_.scan(s, consume);
            }
        }
        if (!stream) {
            std::sort(sorted.begin(), sorted.end(), better);
            result_header(projection);
            for (const auto& row : sorted) result_row(row.values);
            emitted = sorted.size();
        }
        out_ << "END\t" << emitted << '\n';
    }

    Lexer lexer_;
    Token token_;
    Database& db_;
    std::ostream& out_;
    bool approximate_;
};

} // namespace

SqlSession::SqlSession(Database& database, std::ostream& output, bool approximate)
    : database_(database), output_(output), approximate_(approximate) {}

void SqlSession::execute(const std::string& sql) { Parser(sql, database_, output_, approximate_).run(); }

bool sql_has_content(const std::string& sql) { return Lexer(sql).next().type != TokenType::End; }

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
