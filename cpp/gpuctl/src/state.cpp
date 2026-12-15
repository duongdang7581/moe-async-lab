#include "state.hpp"

#include <ctime>
#include <fstream>
#include <sstream>

namespace fs = std::filesystem;

namespace gpuctl {

StateStore::StateStore(const fs::path& base_dir, const std::string& project)
    : path_(base_dir / ".gpuctl" / (project + ".json")) {}

std::optional<json> StateStore::load() const {
    if (!fs::exists(path_)) return std::nullopt;
    std::ifstream in(path_);
    return json::parse(in);
}

void StateStore::save(const json& state) const {
    fs::create_directories(path_.parent_path());
    const fs::path tmp = fs::path(path_).replace_extension(".tmp");
    {
        std::ofstream out(tmp);
        out << state.dump(2) << "\n";
    }
    fs::rename(tmp, path_);  // thay một lần, không để lại file ghi dở
}

void StateStore::remove() const {
    std::error_code ec;
    fs::remove(path_, ec);
}

json new_state(const std::string& project, const std::string& spec_path, bool simulated) {
    char created[32];
    const std::time_t now = std::time(nullptr);
    std::strftime(created, sizeof created, "%Y-%m-%d %H:%M:%S", std::localtime(&now));
    return json{{"project", project},          {"spec", spec_path},           {"simulated", simulated},
                {"created", created},          {"mig_enabled_by_us", json::array()}, {"mig_instances", json::array()},
                {"mps_daemons", json::array()}, {"containers", json::array()},  {"assignments", json::object()}};
}

}  // namespace gpuctl
