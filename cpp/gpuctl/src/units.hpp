// Đọc giá trị theo kiểu Docker: dung lượng (8GiB, 512m) và tỉ lệ (30%, 0.3).
#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace gpuctl {

// "8GiB", "8g", "512MiB" hoặc số byte -> số byte. Giống Docker, k/m/g là bội của 1024.
// numeric = giá trị là số viết trơn trong YAML (8589934592): khi đó hiểu là số byte, giống int() của Python.
int64_t parse_memory(const std::string& value, bool numeric = false);  // ném std::invalid_argument
// "30%", "30" hoặc "0.3" -> 0.3, tức phần SM của một GPU nguyên chiếc.
double parse_fraction(const std::string& value, bool numeric = false);  // ném std::invalid_argument

int64_t to_mib(int64_t nbytes);
int ceil_pct(double frac);  // 0.3 -> 30, 0.301 -> 31; luôn trong [1, 100]
std::string fmt_bytes(std::optional<int64_t> nbytes);
std::string fmt_pct(std::optional<double> frac);

}  // namespace gpuctl
