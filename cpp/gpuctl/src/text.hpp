// Tiện ích chuỗi: tách, nối, trích dẫn kiểu shell, độ rộng UTF-8 để in bảng tiếng Việt thẳng cột.
#pragma once

#include <ostream>
#include <string>
#include <utility>
#include <vector>

namespace gpuctl {

// Biến môi trường giữ thứ tự khai báo (như dict của Python).
using Env = std::vector<std::pair<std::string, std::string>>;

std::string trim(const std::string& s);
std::string lower(std::string s);
bool starts_with(const std::string& s, const std::string& prefix);
bool ends_with(const std::string& s, const std::string& suffix);
std::vector<std::string> split(const std::string& s, char sep);
std::vector<std::string> splitlines(const std::string& s);
std::string join(const std::vector<std::string>& parts, const std::string& sep);
std::string strprintf(const char* fmt, ...) __attribute__((format(printf, 1, 2)));

// Giống shlex.quote / shlex.join / shlex.split của Python (chế độ POSIX).
std::string shell_quote(const std::string& s);
std::string shell_join(const std::vector<std::string>& argv);
std::vector<std::string> shell_split(const std::string& s);  // ném std::invalid_argument

// Số ký tự (code point) của chuỗi UTF-8, để căn cột cho chữ có dấu.
size_t u8len(const std::string& s);
void print_table(std::ostream& out, const std::vector<std::vector<std::string>>& rows,
                 const std::string& indent = "  ");

void env_set(Env& env, const std::string& key, const std::string& value);
void env_erase(Env& env, const std::string& key);
const std::string* env_get(const Env& env, const std::string& key);

}  // namespace gpuctl
