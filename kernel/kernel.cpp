// kernel.cpp - what the server learns from this kernel file: its name and options, the graphics cards it runs on, the
// folders it can load, what a start needs, and how to start it.
#include <algorithm>
#include <cstdlib>
#include <mutex>

#include "engine/memory.h"
#include "gpu/gpu.h"
#include "kernel/engine.h"
#include "kernel/front.h"
#include "kernel/settings.h"
#include "kernel/version.h"
#include "mtmd.h"

namespace qwen4_amd {

using namespace nibbler;

// Vulkan alone needs no certain architecture, but the older cards lack instructions the experts' layers are slow without.
Result<> runs_on(const Device& d) {
    for (const std::string_view family : {"gfx103", "gfx11", "gfx12"})
        if (d.arch.starts_with(family)) return {};
    return fail("this kernel runs on Radeon cards from the RX 6000 series on (gfx1030); {} is {}", d.name, d.arch);
}

namespace {

// llama.cpp has one place for its lines, for the whole kernel file. They go to the server's log: warnings and errors, and
// with QWEN4_AMD_VERBOSE=1 everything, for those who measure.
struct Log {
    std::mutex mutex;
    Host* host = nullptr;
    std::string line;
    ggml_log_level level = GGML_LOG_LEVEL_INFO;
};
Log g_log;

// Warnings that are none here: the draft layer's weights where it is off; how large pictures should be, which the kernel
// decides itself; that experts on the processor are read from the mapped file; and, at the end, a work memory that has
// grown by a megabyte.
bool harmless(std::string_view line) {
    constexpr std::string_view kBegins[] = {"model has unused tensor", "load_hparams: ", "~llama_context: ", "llama_model_loader: tensor overrides"};
    return std::ranges::any_of(kBegins, [&](std::string_view b) { return line.starts_with(b); });
}

void log_line(ggml_log_level level, const char* text, void*) {
    static const bool all = [] {
        const char* v = std::getenv("QWEN4_AMD_VERBOSE");
        return v && *v && *v != '0';
    }();
    std::lock_guard lock(g_log.mutex);
    if (level != GGML_LOG_LEVEL_CONT) g_log.level = level;
    if (!g_log.host || (!all && g_log.level != GGML_LOG_LEVEL_WARN && g_log.level != GGML_LOG_LEVEL_ERROR)) return;
    g_log.line += text;
    for (size_t end; (end = g_log.line.find('\n')) != std::string::npos; g_log.line.erase(0, end + 1))
        if (end > 0 && (all || !harmless(std::string_view(g_log.line).substr(0, end))))
            g_log.host->log(g_log.level == GGML_LOG_LEVEL_ERROR  ? Host::Level::error
                            : g_log.level == GGML_LOG_LEVEL_WARN ? Host::Level::warning
                                                                 : Host::Level::info,
                            std::string_view(g_log.line).substr(0, end));
}

void log_to(Host* host) {
    {
        std::lock_guard lock(g_log.mutex);
        g_log.host = host;
    }
    llama_log_set(log_line, nullptr);
    mtmd_log_set(log_line, nullptr);
}

Result<Device> start_gpu(Host* host) {
    log_to(host);
    return gpu::kAmd.start(host);
}

constexpr double kGiB = 1 << 30;

Result<Model> probe(std::string_view folder) {
    const auto files = model::find_files(model::path_of(folder), {}, true);
    if (!files) return std::unexpected(files.error());
    return Model{"qwen4-35b-a3b", files->max_context};
}

Result<std::unique_ptr<Front>> front(const Start& start) {
    const auto s = settings(start);
    if (!s) return std::unexpected(s.error());
    auto f = QwenFront::open(start, *s);
    if (!f) return std::unexpected(f.error());
    return std::move(*f);
}

// Why the smallest context does not fit, and how many layers' experts would have to stay in the system's memory for it.
std::string too_large(const Settings& s, const Memory& memory, uint64_t free) {
    const auto gib = [](uint64_t bytes) { return static_cast<double>(bytes) / kGiB; };
    std::string text = std::format("the model needs {:.1f} GiB of the graphics card's memory for the smallest context, and {:.1f} GiB are free",
                                   gib(memory.need(kLeastContext).card(s.slots)), gib(free));
    const auto fits = [&](int32_t layers) {
        Settings with = s;
        with.cpu_layers = layers;
        const auto m = Memory::of(with);
        return m && m->largest(free) > 0;
    };
    int32_t low = s.cpu_layers, high = model::kLayers;
    if (low >= high || !fits(high)) return text;
    while (high - low > 1) {
        const int32_t middle = (low + high) / 2;
        (fits(middle) ? high : low) = middle;
    }
    return text + std::format("; --cpu-layers {} would keep enough of it in the system's memory", high);
}

struct Fitted {
    Settings settings;   // with its context
    Need need;
};

// What a start will be: the user's settings, with the context that fits where they leave it open.
Result<Fitted> fitted(const Start& start) {
    auto s = settings(start);
    if (!s) return std::unexpected(s.error());
    const auto card = gpu::card();
    if (!card) return fail(Fault::busy, "{}", card.error().message);
    const auto m = gpu::memory(*card);
    if (!m) return fail(Fault::busy, "{}", m.error().message);
    const uint64_t used = m->used - std::min(m->used, start.freed ? start.freed->gpu : 0);
    const uint64_t free = m->total - std::min(m->total, used + kSpare);

    auto memory = Memory::of(*s);
    if (!memory) return std::unexpected(memory.error());
    int32_t context = s->context > 0 ? s->context : memory->largest(free);
    if (s->pictures_open && s->pictures == Pictures::gpu &&
        (s->context > 0 ? memory->need(context).card(s->slots) > free : context < kRoomyContext)) {
        s->pictures = Pictures::cpu;
        memory = Memory::of(*s);
        if (!memory) return std::unexpected(memory.error());
        if (s->context == 0) context = memory->largest(free);
    }
    if (context == 0) return fail(Fault::busy, "{}", too_large(*s, *memory, free));
    s->context = context;
    // The server may grant the conversations less than the plan has asked for.
    Need need = memory->need(s->context);
    if (start.pool > 0 && start.pool < need.conversations(s->slots)) {
        const uint64_t tokens = start.pool / need.per_token / static_cast<uint64_t>(s->slots);
        if (tokens < static_cast<uint64_t>(kLeastContext))
            return fail(Fault::busy, "the conversations got {} MiB of memory, which is less than {} tokens", start.pool >> 20, kLeastContext);
        s->context = static_cast<int32_t>(tokens / 256 * 256);
        need = memory->need(s->context);
    }
    // Vulkan takes the system's memory when the card's is full, without a word, and everything is slow then.
    if (need.card(s->slots) > free)
        return fail(Fault::busy, "a context of {} tokens needs {:.1f} GiB of the graphics card's memory, and {:.1f} GiB are free: "
                    "a smaller --context, --vision cpu or --cpu-layers needs less",
                    s->context, static_cast<double>(need.card(s->slots)) / kGiB, static_cast<double>(free) / kGiB);
    return Fitted{std::move(*s), need};
}

Result<nibbler::Need> plan(const Start& start) {
    const auto f = fitted(start);
    if (!f) return std::unexpected(f.error());
    const Settings& s = f->settings;
    const Need& n = f->need;
    nibbler::Need out;
    out.device_fixed = n.weights + n.state + n.work + n.pictures;
    out.pool_want = n.conversations(s.slots);
    out.pool_per_token = n.per_token;
    out.pool_min = std::min(out.pool_want, n.per_token * static_cast<uint64_t>(kLeastContext) * static_cast<uint64_t>(s.slots));
    out.pinned = n.mapped;
    out.context = s.context, out.slots = s.slots;
    out.load_seconds = 3 + static_cast<double>(n.weights + n.pictures) / 2.5e9;
    out.abilities = kAbilities;
    out.abilities.pictures = s.pictures != Pictures::off;
    const auto mib = [](uint64_t bytes) { return bytes >> 20; };
    out.detail = std::format("{{\"weights_mib\":{},\"state_mib\":{},\"conversations_mib\":{},\"work_mib\":{},\"pictures_mib\":{},"
                             "\"mapped_mib\":{},\"tables_in_ram_mib\":{},\"pictures\":\"{}\",\"draft\":{},\"copy\":{}}}",
                             mib(n.weights), mib(n.state), mib(out.pool_want), mib(n.work), mib(n.pictures), mib(n.mapped), mib(n.ram),
                             s.pictures == Pictures::gpu ? "gpu" : s.pictures == Pictures::cpu ? "cpu" : "off", s.draft, s.copy);
    return out;
}

Result<std::unique_ptr<Engine>> open(const Start& start) {
    log_to(start.host);
    if (!gpu::device()) return fail(Fault::broken, "the graphics card has not been started");
    const auto f = fitted(start);
    if (!f) return std::unexpected(f.error());
    return open_engine(f->settings, *start.front, gpu::device(), start.turns);
}

const Gpu kGpu = {.maker = gpu::kAmd.maker, .start = start_gpu, .memory = gpu::kAmd.memory, .held = gpu::kAmd.held};

const Kernel kernel = {
    .name = "qwen4_amd",
    .version = kVersion,
    .commit = kCommit,
    .options = options(),
    .gpu = &kGpu,
    .runs_on = runs_on,
    .probe = probe,
    .front = front,
    .plan = plan,
    .open = open,
};

}  // namespace
}  // namespace qwen4_amd

NIBBLER_KERNEL(qwen4_amd::kernel)
