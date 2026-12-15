#include "text.hpp"

#include <algorithm>
#include <cctype>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace gpuctl {

std::string trim(const std::string& s) {
    const char* ws = " \t\r\n\f\v";
    const auto b = s.find_first_not_of(ws);
    if (b == std::string::npos) return "";
    const auto e = s.find_last_not_of(ws);
    return s.substr(b, e - b + 1);
}

std::string lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool starts_with(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> parts;
    size_t start = 0;
    while (true) {
        const auto pos = s.find(sep, start);
        if (pos == std::string::npos) {
            parts.push_back(s.substr(start));
            return parts;
        }
        parts.push_back(s.substr(start, pos - start));
        start = pos + 1;
    }
}

std::vector<std::string> splitlines(const std::string& s) {
    std::vector<std::string> lines = split(s, '\n');
    if (!lines.empty() && lines.back().empty()) lines.pop_back();  // "a\nb\n" -> ["a", "b"]
    for (auto& line : lines) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
    }
    return lines;
}

std::string join(const std::vector<std::string>& parts, const std::string& sep) {
    std::string out;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i) out += sep;
        out += parts[i];
    }
    return out;
}

std::string strprintf(const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    va_list copy;
    va_copy(copy, args);
    const int n = std::vsnprintf(nullptr, 0, fmt, copy);
    va_end(copy);
    std::string out(n > 0 ? static_cast<size_t>(n) : 0, '\0');
    if (n > 0) std::vsnprintf(out.data(), out.size() + 1, fmt, args);
    va_end(args);
    return out;
}

std::string shell_quote(const std::string& s) {
    if (s.empty()) return "''";
    const bool safe = std::all_of(s.begin(), s.end(), [](unsigned char c) {
        return std::isalnum(c) || std::strchr("@%+=:,./_-", c) != nullptr;
    });
    if (safe) return s;
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\"'\"'";
        else out += c;
    }
    return out + "'";
}

std::string shell_join(const std::vector<std::string>& argv) {
    std::vector<std::string> quoted;
    quoted.reserve(argv.size());
    for (const auto& a : argv) quoted.push_back(shell_quote(a));
    return join(quoted, " ");
}

std::vector<std::string> shell_split(const std::string& s) {
    enum class State { Normal, Single, Double };
    std::vector<std::string> out;
    std::string cur;
    bool in_word = false;
    State state = State::Normal;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (state == State::Single) {
            if (c == '\'') state = State::Normal;
            else cur += c;
            continue;
        }
        if (state == State::Double) {
            if (c == '"') state = State::Normal;
            else if (c == '\\' && i + 1 < s.size() && (s[i + 1] == '\\' || s[i + 1] == '"')) cur += s[++i];
            else cur += c;
            continue;
        }
        if (std::isspace(static_cast<unsigned char>(c))) {
            if (in_word) {
                out.push_back(cur);
                cur.clear();
                in_word = false;
            }
        } else if (c == '\'') {
            state = State::Single;
            in_word = true;
        } else if (c == '"') {
            state = State::Double;
            in_word = true;
        } else if (c == '\\') {
            if (i + 1 >= s.size()) throw std::invalid_argument("dấu \\ ở cuối chuỗi");
            cur += s[++i];
            in_word = true;
        } else {
            cur += c;
            in_word = true;
        }
    }
    if (state != State::Normal) throw std::invalid_argument("dấu nháy chưa đóng");
    if (in_word) out.push_back(cur);
    return out;
}

size_t u8len(const std::string& s) {
    size_t n = 0;
    for (unsigned char c : s) {
        if ((c & 0xC0) != 0x80) ++n;
    }
    return n;
}

void print_table(std::ostream& out, const std::vector<std::vector<std::string>>& rows, const std::string& indent) {
    if (rows.empty()) return;
    std::vector<size_t> widths(rows[0].size(), 0);
    for (const auto& r : rows) {
        for (size_t i = 0; i < r.size() && i < widths.size(); ++i) widths[i] = std::max(widths[i], u8len(r[i]));
    }
    for (const auto& r : rows) {
        std::string line;
        for (size_t i = 0; i < r.size(); ++i) {
            if (i) line += "  ";
            line += r[i];
            if (i < widths.size()) line.append(widths[i] - u8len(r[i]), ' ');
        }
        while (!line.empty() && line.back() == ' ') line.pop_back();
        out << indent << line << "\n";
    }
}

void env_set(Env& env, const std::string& key, const std::string& value) {
    for (auto& kv : env) {
        if (kv.first == key) {
            kv.second = value;
            return;
        }
    }
    env.emplace_back(key, value);
}

void env_erase(Env& env, const std::string& key) {
    env.erase(std::remove_if(env.begin(), env.end(), [&](const auto& kv) { return kv.first == key; }), env.end());
}

const std::string* env_get(const Env& env, const std::string& key) {
    for (const auto& kv : env) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}

}  // namespace gpuctl
