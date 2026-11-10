#include "protocol.hpp"
#include "sql.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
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
        // Precedence: --data-dir argument > MVD_DATA_DIR environment > "data".
        // The container image sets MVD_DATA_DIR=/data so that overriding the
        // image CMD (for example with only --mode ann) keeps using the volume.
        std::filesystem::path directory = "data";
        if (const char* configured = std::getenv("MVD_DATA_DIR"); configured && *configured)
            directory = std::filesystem::path(configured);
        bool line_mode = false;
        bool approximate = false;
        bool json_protocol = true;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--data-dir" && i + 1 < argc) directory = std::filesystem::path(argv[++i]);
            else if (arg == "--protocol" && i + 1 < argc) {
                const std::string value = argv[++i];
                if (value != "json" && value != "text") throw std::runtime_error("invalid --protocol");
                json_protocol = value == "json";
            } else if (arg == "--input" && i + 1 < argc) {
                const std::string value = argv[++i];
                if (value != "line" && value != "sql") throw std::runtime_error("invalid --input");
                line_mode = value == "line";
            } else if (arg == "--mode" && i + 1 < argc) {
                const std::string value = argv[++i];
                if (value != "exact" && value != "ann") throw std::runtime_error("invalid --mode");
                approximate = value == "ann";
            } else if (arg == "--help") {
                std::cout << "minivectordb [--data-dir PATH] [--protocol json|text]\n"
                             "             [--input sql|line] [--mode exact|ann]\n"
                             "data directory: --data-dir, else $MVD_DATA_DIR, else ./data\n"
                             "protocol: json (default, official JSONL) or text (local tools)\n";
                return 0;
            } else {
                throw std::runtime_error("unknown argument: " + arg);
            }
        }
        mvd::Database db(directory);
        if (json_protocol) {
            // ready is emitted only after the journal is recovered and the
            // vector index snapshots are initialized by Database's constructor.
            std::cout << "{\"type\":\"ready\"}\n" << std::flush;
            return mvd::run_json_protocol(db, std::cin, std::cout, std::cerr);
        }
        auto sink = mvd::make_text_sink(std::cout);
        mvd::SqlSession session(db, *sink, approximate);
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