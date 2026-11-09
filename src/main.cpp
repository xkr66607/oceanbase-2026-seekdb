#include "sql.hpp"

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <string>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {

class Protocol {
public:
    explicit Protocol(mvd::SqlSession& session) : session_(session) {}

    void statement(const std::string& text) {
        try {
            session_.execute(text);
        } catch (const mvd::SqlError& error) {
            std::cout << "ERROR\t" << error.code << '\t' << mvd::escape_field(error.what()) << '\n';
        }
        std::cout.flush();
        if (!std::cout) throw std::runtime_error("cannot write protocol output");
    }

    bool line(std::string line, bool line_mode) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (state_ == State::Plain && blank()) {
            if (line == ".quit") return false;
        }
        if (line_mode) {
            statement(line);
            return true;
        }
        line.push_back('\n');
        for (std::size_t i = 0; i < line.size(); ++i) {
            const char c = line[i];
            const char next = i + 1 < line.size() ? line[i + 1] : '\0';
            pending_ += c;
            switch (state_) {
            case State::String:
            case State::Name:
                if ((state_ == State::String && c == '\\' && next != '\0')
                    || (c == delimiter_ && next == delimiter_)) {
                    pending_ += line[++i];
                } else if (c == delimiter_) {
                    state_ = State::Plain;
                }
                break;
            case State::LineComment:
                if (c == '\n') state_ = State::Plain;
                break;
            case State::BlockComment:
                if (c == '*' && next == '/') {
                    pending_ += line[++i];
                    state_ = State::Plain;
                }
                break;
            case State::Plain:
                if (c == '\'' || c == char(96)) {
                    delimiter_ = c;
                    state_ = c == '\'' ? State::String : State::Name;
                } else if (c == '-' && next == '-') {
                    state_ = State::LineComment;
                    pending_ += line[++i];
                } else if (c == '/' && next == '*') {
                    state_ = State::BlockComment;
                    pending_ += line[++i];
                } else if (c == ';') {
                    statement(pending_);
                    pending_.clear();
                }
                break;
            }
        }
        if (state_ == State::Plain) {
            try {
                if (!mvd::sql_has_content(pending_)) pending_.clear();
            } catch (const mvd::SqlError&) {
                // Let the complete statement report its error.
            }
        }
        return true;
    }

    void finish() {
        if (!blank()) statement(pending_);
        pending_.clear();
    }

private:
    enum class State { Plain, String, Name, LineComment, BlockComment };

    bool blank() const {
        return std::all_of(pending_.begin(), pending_.end(), [](char c) {
            return c == ' ' || c == '\t' || c == '\n' || c == '\r';
        });
    }

    mvd::SqlSession& session_;
    std::string pending_;
    State state_ = State::Plain;
    char delimiter_ = '\0';
};

} // namespace

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    try {
        std::filesystem::path directory = "data";
        bool line_mode = false;
        bool approximate = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--data-dir" && i + 1 < argc) directory = std::filesystem::u8path(argv[++i]);
            else if (arg == "--input" && i + 1 < argc) {
                const std::string value = argv[++i];
                if (value != "line" && value != "sql") throw std::runtime_error("invalid --input");
                line_mode = value == "line";
            } else if (arg == "--mode" && i + 1 < argc) {
                const std::string value = argv[++i];
                if (value != "exact" && value != "ann") throw std::runtime_error("invalid --mode");
                approximate = value == "ann";
            } else if (arg == "--help") {
                std::cout << "minivectordb [--data-dir PATH] [--input sql|line] [--mode exact|ann]\n";
                return 0;
            } else {
                throw std::runtime_error("unknown argument: " + arg);
            }
        }
        mvd::Database db(directory);
        mvd::SqlSession session(db, std::cout, approximate);
        Protocol protocol(session);
        std::cout << "READY\n" << std::flush;
        std::string line;
        bool quit = false;
        while (std::getline(std::cin, line)) {
            if (!protocol.line(std::move(line), line_mode)) { quit = true; break; }
        }
        if (!quit) {
            if (!std::cin.eof()) throw std::runtime_error("cannot read protocol input");
            protocol.finish();
        }
        db.close();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "minivectordb: " << e.what() << '\n';
        return 1;
    }
}
