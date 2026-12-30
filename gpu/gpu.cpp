// gpu.cpp - the card by the Linux driver's files, and Vulkan's view of the same card (gpu.h).
#include "gpu/gpu.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#include "gpu/vulkan.h"

namespace qwen4_amd::gpu {

namespace fs = std::filesystem;

namespace {

constexpr uint64_t kAmdVendor = 0x1002;

std::atomic<ggml_backend_dev_t> g_device{nullptr};

uint64_t number_in(const fs::path& file) {
    std::ifstream in(file);
    uint64_t n = 0;
    return in >> n ? n : 0;
}

// The lines "name value" of a file.
std::map<std::string, uint64_t> properties(const fs::path& file) {
    std::map<std::string, uint64_t> p;
    std::ifstream in(file);
    std::string name;
    for (uint64_t value = 0; in >> name >> value;) p[name] = value;
    return p;
}

fs::path files_of(const Card& c) { return fs::path("/sys/bus/pci/devices") / c.pci; }

// "MemAvailable:   59662216 kB"
uint64_t ram_free() {
    std::ifstream in("/proc/meminfo");
    std::string name, unit;
    uint64_t value = 0;
    while (in >> name >> value) {
        std::getline(in, unit);
        if (name == "MemAvailable:") return value * 1024;
    }
    return 0;
}

Result<nibbler::Device> start(nibbler::Host*) {
    const auto c = card();
    if (!c) return std::unexpected(c.error());
    // Kernel files share the process, but each has its own copy of Vulkan's side and starts it once.
    static std::mutex mutex;
    std::lock_guard lock(mutex);
    ggml_backend_dev_props props{};
    if (!has_vulkan()) return fail("Vulkan is not installed: the graphics card needs the packages libvulkan1 and mesa-vulkan-drivers");
    ggml_backend_dev_t found = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && !found; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        ggml_backend_dev_get_props(d, &props);
        if (props.device_id && c->pci == props.device_id) found = d;
    }
    if (!found) return fail("Vulkan does not see the graphics card at {}: is its driver installed (mesa-vulkan-drivers)?", c->pci);
    g_device = found;
    const auto m = memory(*c);
    return nibbler::Device{.arch = c->arch,
                           .name = props.description ? props.description : c->arch,
                           .units = c->units,
                           .shares_memory = c->shares_memory,
                           .memory = m ? m->total : props.memory_total,
                           .driver = "Vulkan"};
}

Result<nibbler::Memory> free_memory() {
    const auto c = card();
    if (!c) return std::unexpected(c.error());
    const auto m = memory(*c);
    if (!m) return std::unexpected(m.error());
    nibbler::Memory out;
    out.gpu = m->total - std::min(m->total, m->used);
    out.most = out.gpu + m->borrowed_total - std::min(m->borrowed_total, m->borrowed_used);
    out.ram = m->ram_free;
    out.mapped = m->borrowed_total - std::min(m->borrowed_total, m->borrowed_used);
    out.one = c->shares_memory;
    return out;
}

Result<nibbler::Gpu::Held> held() {
    const auto c = card();
    if (!c) return std::unexpected(c.error());
    const Own o = own(*c);
    return nibbler::Gpu::Held{.memory = {.gpu = o.card, .mapped = o.borrowed}, .process = true};
}

}  // namespace

const nibbler::Gpu kAmd = {.maker = "amd", .start = start, .memory = free_memory, .held = held};

Result<Card> card() {
    std::error_code error;
    Card best;
    uint64_t most = 0;
    for (const auto& node : fs::directory_iterator("/sys/class/kfd/kfd/topology/nodes", error)) {
        auto p = properties(node.path() / "properties");
        const uint64_t v = p["gfx_target_version"];   // 100300 is gfx1030: two digits each, the last two as one hex digit
        if (p["vendor_id"] != kAmdVendor || v == 0) continue;
        const uint64_t at = p["location_id"];
        Card c{.pci = std::format("{:04x}:{:02x}:{:02x}.{}", p["domain"], at >> 8 & 0xff, at >> 3 & 0x1f, at & 7),
               .arch = std::format("gfx{}{:x}{:x}", v / 10000, v / 100 % 100, v % 100),
               .units = static_cast<int32_t>(p["simd_count"] / std::max<uint64_t>(1, p["simd_per_cu"])),
               .shares_memory = p["cpu_cores_count"] > 0};
        if (const uint64_t size = number_in(files_of(c) / "mem_info_vram_total"); size > most) most = size, best = std::move(c);
    }
    if (most == 0) return fail("this computer has no AMD graphics card, or its driver (amdgpu) is not running");
    return best;
}

Result<CardMemory> memory(const Card& c) {
    const fs::path dir = files_of(c);
    CardMemory m{.total = number_in(dir / "mem_info_vram_total"),
                 .used = number_in(dir / "mem_info_vram_used"),
                 .borrowed_total = number_in(dir / "mem_info_gtt_total"),
                 .borrowed_used = number_in(dir / "mem_info_gtt_used"),
                 .ram_free = ram_free()};
    if (m.total == 0) return fail("the driver does not say how much memory the card at {} has", c.pci);
    return m;
}

// The driver lists its clients among the process's open files; several files can be one client.
Own own(const Card& c) {
    std::map<std::string, Own> clients;
    std::error_code error;
    for (const auto& entry : fs::directory_iterator("/proc/self/fdinfo", error)) {
        std::ifstream in(entry.path());
        std::string line, client;
        bool here = false;
        Own o;
        while (std::getline(in, line)) {
            const size_t colon = line.find(':');
            if (colon == line.npos) continue;
            const std::string_view name = std::string_view(line).substr(0, colon);
            std::string_view value = std::string_view(line).substr(colon + 1);
            value.remove_prefix(std::min(value.find_first_not_of(" \t"), value.size()));
            const auto kib = [&] {
                uint64_t n = 0;
                std::from_chars(value.data(), value.data() + value.size(), n);
                return n * 1024;
            };
            if (name == "drm-pdev") here = value == c.pci;
            else if (name == "drm-client-id") client = value;
            else if (name == "drm-memory-vram") o.card = kib();
            else if (name == "drm-memory-gtt") o.borrowed = kib();
        }
        if (here && !client.empty()) clients[client] = o;
    }
    Own sum;
    for (const auto& [client, o] : clients) sum.card += o.card, sum.borrowed += o.borrowed;
    return sum;
}

Closing::Closing() {
    if (const auto c = card())
        if (const auto m = memory(*c)) used_ = m->used, own_ = own(*c).card;
}

void Closing::wait() const {
    const auto c = card();
    if (!c || own_ == 0) return;
    const uint64_t left = own(*c).card, given_up = own_ - std::min(own_, left);
    constexpr uint64_t kOthers = 256ull << 20;   // other programs' needs change meanwhile
    for (int i = 0; i < 100; ++i) {
        const auto m = memory(*c);
        if (!m || m->used + given_up <= used_ + kOthers) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

ggml_backend_dev_t device() { return g_device; }

}  // namespace qwen4_amd::gpu
