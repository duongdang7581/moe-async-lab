// Ghi lại mọi thứ `up` đã tạo, để `down` dọn đúng và đủ (kể cả khi `up` dừng giữa chừng).
// Cùng định dạng JSON với bản Python.
#pragma once

#include <filesystem>
#include <optional>
#include <string>

#include <nlohmann/json.hpp>

namespace gpuctl {

using json = nlohmann::ordered_json;

class StateStore {
public:
    StateStore(const std::filesystem::path& base_dir, const std::string& project);
    std::optional<json> load() const;
    void save(const json& state) const;
    void remove() const;
    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

json new_state(const std::string& project, const std::string& spec_path, bool simulated);

}  // namespace gpuctl
