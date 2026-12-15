#include "units.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <regex>
#include <stdexcept>

#include "text.hpp"

namespace gpuctl {

namespace {

// Thông báo lỗi in số không kèm nháy, chuỗi thì có nháy, như repr() bên bản Python.
std::string shown(const std::string& value, bool numeric) { return numeric ? value : "'" + value + "'"; }

// Đổi sang số byte, chặn tràn int64 thay vì để hành vi không xác định.
int64_t to_bytes(double value, const std::string& what) {
    if (!(value < 9.0e18)) throw std::invalid_argument("dung lượng quá lớn: " + what);
    return static_cast<int64_t>(value);  // bỏ phần lẻ, như int() của Python
}

}  // namespace

int64_t parse_memory(const std::string& value, bool numeric) {
    static const std::regex re(R"(\s*(\d+(?:\.\d+)?)\s*([A-Za-z]*)\s*)");
    static const std::map<std::string, int64_t> units = {
        {"", 1}, {"b", 1},
        {"k", 1LL << 10}, {"kb", 1LL << 10}, {"kib", 1LL << 10},
        {"m", 1LL << 20}, {"mb", 1LL << 20}, {"mib", 1LL << 20},
        {"g", 1LL << 30}, {"gb", 1LL << 30}, {"gib", 1LL << 30},
        {"t", 1LL << 40}, {"tb", 1LL << 40}, {"tib", 1LL << 40},
    };
    const std::string what = shown(value, numeric);
    const std::string bad = "không đọc được dung lượng " + what + " (ví dụ hợp lệ: 8GiB, 512MiB, 4g)";
    int64_t nbytes = 0;
    try {
        if (numeric) {
            std::string digits;
            for (char c : value) {
                if (c != '_') digits += c;  // YAML cho viết 1_000_000
            }
            nbytes = to_bytes(std::stod(digits), what);
        } else {
            std::smatch m;
            if (!std::regex_match(value, m, re)) throw std::invalid_argument(bad);
            const auto unit = units.find(lower(m[2].str()));
            if (unit == units.end()) throw std::invalid_argument(bad);
            nbytes = to_bytes(std::stod(m[1].str()) * static_cast<double>(unit->second), what);
        }
    } catch (const std::out_of_range&) {  // số quá dài cho double
        throw std::invalid_argument("dung lượng quá lớn: " + what);
    }
    if (nbytes <= 0) throw std::invalid_argument("dung lượng phải lớn hơn 0: " + what);
    return nbytes;
}

double parse_fraction(const std::string& value, bool numeric) {
    const std::string text = trim(value);
    const std::string what = shown(value, numeric);
    const std::string bad = "không đọc được tỉ lệ SM " + what + " (ví dụ hợp lệ: 30%, 0.3)";
    const bool percent = ends_with(text, "%");
    std::string number;
    for (char c : percent ? trim(text.substr(0, text.size() - 1)) : text) {
        if (!(numeric && c == '_')) number += c;
    }
    double frac = 0;
    try {
        size_t used = 0;
        frac = std::stod(number, &used);
        if (used != number.size()) throw std::invalid_argument(bad);
    } catch (const std::logic_error&) {  // invalid_argument hoặc out_of_range
        throw std::invalid_argument(bad);
    }
    if (percent) frac /= 100;
    else if (frac > 1) frac /= 100;  // viết 30 nghĩa là 30%
    if (!(frac > 0 && frac <= 1)) throw std::invalid_argument("tỉ lệ SM phải nằm trong khoảng (0%, 100%]: " + what);
    return frac;
}

int64_t to_mib(int64_t nbytes) { return nbytes / (1LL << 20); }

int ceil_pct(double frac) {
    const double rounded = std::round(frac * 100 * 1e6) / 1e6;  // tránh 30.000000000000004 -> 31
    return std::clamp(static_cast<int>(std::ceil(rounded)), 1, 100);
}

std::string fmt_bytes(std::optional<int64_t> nbytes) {
    if (!nbytes || *nbytes == 0) return "-";
    if (*nbytes >= (1LL << 30)) return strprintf("%.1f GiB", static_cast<double>(*nbytes) / (1LL << 30));
    return strprintf("%.0f MiB", static_cast<double>(*nbytes) / (1LL << 20));
}

std::string fmt_pct(std::optional<double> frac) {
    if (!frac) return "-";
    return strprintf("%.0f%%", *frac * 100);
}

}  // namespace gpuctl
