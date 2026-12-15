#include "spec.hpp"

#include <pwd.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <regex>
#include <set>

#include <yaml-cpp/yaml.h>

#include "units.hpp"

namespace fs = std::filesystem;

namespace gpuctl {
namespace {

const std::set<std::string> kServiceKeys = {"image", "command", "environment", "volumes", "ports", "user",
                                            "working_dir", "cpus", "cpuset", "mem_limit", "x-docker-args", "gpu"};
const std::set<std::string> kGpuKeys = {"sm", "memory", "isolation", "device"};

bool present(const YAML::Node& node) { return node.IsDefined() && !node.IsNull(); }

std::string scalar(const YAML::Node& node, const std::string& what) {
    if (!node.IsScalar()) throw SpecError(what + " phải là một giá trị đơn");
    return node.Scalar();
}

std::optional<std::string> opt_scalar(const YAML::Node& node, const std::string& what) {
    if (!present(node)) return std::nullopt;
    return scalar(node, what);
}

std::vector<std::string> string_list(const YAML::Node& node, const std::string& what) {
    std::vector<std::string> out;
    if (!present(node)) return out;
    if (!node.IsSequence()) throw SpecError(what + " phải là một danh sách");
    for (const auto& item : node) out.push_back(scalar(item, what + " (từng phần tử)"));
    return out;
}

// Số viết trơn trong YAML (30, 0.3, 8589934592), thứ PyYAML đọc thành int/float. Dùng để hiểu và báo lỗi giống
// bản Python: số thì không kèm nháy, chuỗi thì có.
bool yaml_number(const YAML::Node& node) {
    static const std::regex re(R"([-+]?(0|[1-9][0-9_]*)|[-+]?[0-9][0-9_]*\.[0-9_]*([eE][-+][0-9]+)?)");
    return node.IsScalar() && node.Tag() == "?" && std::regex_match(node.Scalar(), re);
}

// Chuẩn hóa như pathlib của Python: bỏ "//", "." và "/" ở cuối, giữ nguyên "..".
std::string pure_path(const std::string& path) {
    std::vector<std::string> parts;
    for (const auto& part : split(path, '/')) {
        if (!part.empty() && part != ".") parts.push_back(part);
    }
    const std::string out = (starts_with(path, "/") ? "/" : "") + join(parts, "/");
    return out.empty() ? "." : out;
}

// "~" và "~/x" -> thư mục home; "~ten/x" -> home của người dùng "ten" (như expanduser của Python).
std::string expand_user(const std::string& path) {
    const auto slash = path.find('/');
    const std::string user = path.substr(1, slash == std::string::npos ? std::string::npos : slash - 1);
    std::string home;
    if (user.empty()) {
        if (const char* env = std::getenv("HOME")) home = env;
        else if (const passwd* pw = getpwuid(getuid())) home = pw->pw_dir;
    } else if (const passwd* pw = getpwnam(user.c_str())) {
        home = pw->pw_dir;
    }
    if (home.empty()) throw SpecError("không tìm được thư mục home cho '" + path + "'");
    while (home.size() > 1 && ends_with(home, "/")) home.pop_back();
    return home + (slash == std::string::npos ? "" : path.substr(slash));
}

// './results:/app/results' -> đường dẫn tuyệt đối, vì docker run -v cần đường dẫn đầy đủ.
std::string resolve_volume(const std::string& volume, const fs::path& base_dir) {
    if (!(starts_with(volume, "./") || starts_with(volume, "../") || starts_with(volume, "~"))) return volume;
    const auto colon = volume.find(':');
    const std::string host = volume.substr(0, colon);
    const std::string rest = colon == std::string::npos ? "" : volume.substr(colon);
    fs::path host_path = pure_path(starts_with(host, "~") ? expand_user(host) : host);
    if (!host_path.is_absolute()) host_path = fs::weakly_canonical(base_dir / host_path);
    return host_path.string() + rest;
}

GpuRequest parse_gpu(const std::string& name, const YAML::Node& raw) {
    if (!raw.IsMap()) throw SpecError(name + ".gpu phải là mapping, ví dụ {sm: 30%, memory: 8GiB}");
    std::vector<std::string> unknown;
    for (const auto& kv : raw) {
        const auto key = kv.first.as<std::string>();
        if (!kGpuKeys.count(key)) unknown.push_back(key);
    }
    if (!unknown.empty()) {
        std::sort(unknown.begin(), unknown.end());
        throw SpecError(name + ".gpu: khóa không hỗ trợ " + join(unknown, ", ") + " (dùng: sm, memory, isolation, device)");
    }
    GpuRequest req;
    req.isolation = present(raw["isolation"]) ? lower(scalar(raw["isolation"], name + ".gpu.isolation")) : "soft";
    if (req.isolation != "hard" && req.isolation != "soft" && req.isolation != "none") {
        throw SpecError(name + ".gpu.isolation phải là hard, soft hoặc none (đang là '" + req.isolation + "')");
    }
    try {
        if (present(raw["sm"])) req.sm = parse_fraction(scalar(raw["sm"], name + ".gpu.sm"), yaml_number(raw["sm"]));
        if (present(raw["memory"])) {
            req.memory = parse_memory(scalar(raw["memory"], name + ".gpu.memory"), yaml_number(raw["memory"]));
        }
    } catch (const std::invalid_argument& e) {
        throw SpecError(name + ".gpu: " + e.what());
    }
    if (present(raw["device"])) {
        const std::string text = raw["device"].IsScalar() ? raw["device"].Scalar() : "";
        const bool digits = !text.empty() && std::all_of(text.begin(), text.end(), [](unsigned char c) {
            return std::isdigit(c);
        });
        if (!digits) throw SpecError(name + ".gpu.device phải là số thứ tự GPU (0, 1, ...)");
        req.device = std::stoi(text);
    }
    return req;
}

Service parse_service(const std::string& name, const YAML::Node& raw, Spec& spec) {
    static const std::regex name_re("[A-Za-z0-9][A-Za-z0-9_.-]*");
    if (!std::regex_match(name, name_re)) throw SpecError("tên dịch vụ không hợp lệ: '" + name + "'");
    if (present(raw) && !raw.IsMap()) throw SpecError(name + ": phải là một mapping");
    const YAML::Node node = present(raw) ? raw : YAML::Node(YAML::NodeType::Map);

    std::vector<std::string> unknown;
    for (const auto& kv : node) {
        const auto key = kv.first.as<std::string>();
        if (!kServiceKeys.count(key)) unknown.push_back(key);
    }
    if (!unknown.empty()) {
        std::sort(unknown.begin(), unknown.end());
        spec.warnings.push_back(name + ": bỏ qua khóa chưa hỗ trợ: " + join(unknown, ", "));
    }

    Service svc;
    svc.name = name;
    const auto image = opt_scalar(node["image"], name + ".image");
    if (!image || image->empty()) throw SpecError(name + ": thiếu image");
    svc.image = *image;

    const YAML::Node command = node["command"];
    if (present(command)) {
        if (command.IsScalar()) {
            try {
                svc.command = shell_split(command.Scalar());
            } catch (const std::invalid_argument& e) {
                throw SpecError(name + ".command: " + e.what());
            }
        } else if (command.IsSequence()) {
            svc.command = string_list(command, name + ".command");
        } else {
            throw SpecError(name + ": command phải là chuỗi hoặc danh sách");
        }
    }

    const YAML::Node env = node["environment"];
    if (present(env)) {
        if (env.IsMap()) {
            for (const auto& kv : env) {
                const std::string key = kv.first.as<std::string>();
                env_set(svc.environment, key, present(kv.second) ? scalar(kv.second, name + ".environment." + key) : "");
            }
        } else if (env.IsSequence()) {
            for (const auto& item : env) {
                const auto text = scalar(item, name + ".environment (từng phần tử)");
                const auto eq = text.find('=');
                env_set(svc.environment, text.substr(0, eq), eq == std::string::npos ? "" : text.substr(eq + 1));
            }
        } else {
            throw SpecError(name + ": environment phải là mapping hoặc danh sách KEY=VALUE");
        }
    }

    for (const auto& v : string_list(node["volumes"], name + ".volumes")) svc.volumes.push_back(resolve_volume(v, spec.base_dir));
    svc.ports = string_list(node["ports"], name + ".ports");
    svc.docker_args = string_list(node["x-docker-args"], name + ".x-docker-args");
    svc.user = opt_scalar(node["user"], name + ".user");
    svc.working_dir = opt_scalar(node["working_dir"], name + ".working_dir");
    svc.cpus = opt_scalar(node["cpus"], name + ".cpus");
    svc.cpuset = opt_scalar(node["cpuset"], name + ".cpuset");
    svc.mem_limit = opt_scalar(node["mem_limit"], name + ".mem_limit");

    const YAML::Node gpu = node["gpu"];
    if (present(gpu)) {
        bool flag = false;
        if (gpu.IsScalar() && YAML::convert<bool>::decode(gpu, flag)) {
            if (flag) svc.gpu = GpuRequest{};  // gpu: true -> mặc định
        } else {
            svc.gpu = parse_gpu(name, gpu);
        }
    }
    return svc;
}

Spec parse_spec(const YAML::Node& data, const fs::path& base_dir, const std::string& default_name) {
    if (present(data) && !data.IsMap()) throw SpecError("file khai báo phải là một mapping YAML");
    const YAML::Node root = present(data) ? data : YAML::Node(YAML::NodeType::Map);

    Spec spec;
    const std::string raw_name = present(root["name"]) ? root["name"].as<std::string>() : default_name;
    std::string project = std::regex_replace(lower(raw_name), std::regex("[^a-z0-9_-]+"), "-");
    const auto b = project.find_first_not_of('-');
    project = b == std::string::npos ? "" : project.substr(b, project.find_last_not_of('-') - b + 1);
    spec.project = project.empty() ? "stack" : project;
    spec.base_dir = base_dir;

    const YAML::Node opts = root["x-gpuctl"];
    if (present(opts)) {
        if (!opts.IsMap()) throw SpecError("x-gpuctl phải là một mapping");
        if (present(opts["allow_degrade"]) && !YAML::convert<bool>::decode(opts["allow_degrade"], spec.allow_degrade)) {
            throw SpecError("x-gpuctl.allow_degrade phải là true hoặc false");
        }
    }
    const YAML::Node services = root["services"];
    if (!present(services) || !services.IsMap() || services.size() == 0) {
        throw SpecError("cần khối services: với ít nhất một dịch vụ");
    }
    for (const auto& kv : services) spec.services.push_back(parse_service(kv.first.as<std::string>(), kv.second, spec));
    return spec;
}

}  // namespace

const Service& Spec::service(const std::string& name) const {
    for (const auto& s : services) {
        if (s.name == name) return s;
    }
    throw SpecError("không có dịch vụ " + name);
}

Spec load_spec(const fs::path& path) {
    const fs::path full = fs::weakly_canonical(fs::absolute(path));
    if (!fs::exists(full)) throw SpecError("không thấy file " + full.string());
    try {
        Spec spec = parse_spec(YAML::LoadFile(full.string()), full.parent_path(), full.stem().string());
        spec.path = full;
        return spec;
    } catch (const YAML::ParserException& e) {
        throw SpecError(full.filename().string() + ": YAML lỗi: " + e.what());
    } catch (const YAML::Exception& e) {
        throw SpecError(full.filename().string() + ": " + e.what());
    }
}

Spec parse_spec_text(const std::string& yaml_text, const fs::path& base_dir, const std::string& default_name) {
    try {
        return parse_spec(YAML::Load(yaml_text), base_dir, default_name);
    } catch (const YAML::Exception& e) {
        throw SpecError(std::string("YAML lỗi: ") + e.what());
    }
}

}  // namespace gpuctl
