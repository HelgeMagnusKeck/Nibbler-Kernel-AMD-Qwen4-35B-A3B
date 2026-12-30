// loaded.cpp - loading the model with llama.cpp (loaded.h).
#include "engine/loaded.h"

#include <algorithm>
#include <format>
#include <thread>

namespace qwen4_amd {

namespace {

llama_context_params context_params(const Settings& s, int32_t threads) {
    llama_context_params p = llama_context_default_params();
    p.n_ctx = static_cast<uint32_t>(s.context) * static_cast<uint32_t>(s.slots);
    p.n_batch = static_cast<uint32_t>(s.chunk);
    p.n_ubatch = static_cast<uint32_t>(s.step);
    p.n_seq_max = static_cast<uint32_t>(s.slots);
    p.n_threads = p.n_threads_batch = threads;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    p.type_k = p.type_v = type_of(s.precision);
    p.offload_kqv = p.op_offload = true;
    p.kv_unified = false;
    p.no_perf = true;
    return p;
}

}  // namespace

// A second thread on a core slows down what runs here.
int32_t threads_of(const Settings& s) {
    return s.threads > 0 ? s.threads : std::max(1, static_cast<int32_t>(std::thread::hardware_concurrency()) / 2);
}

ggml_type type_of(Precision precision) {
    switch (precision) {
    case Precision::q8: return GGML_TYPE_Q8_0;
    case Precision::f16: return GGML_TYPE_F16;
    case Precision::q4: break;
    }
    return GGML_TYPE_Q4_0;
}

Result<std::unique_ptr<Loaded>> Loaded::open(const Settings& s, ggml_backend_dev_t device, bool dry) {
    auto l = std::make_unique<Loaded>();
    const int32_t threads = threads_of(s);

    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devices[] = {device, nullptr};
    mp.devices = devices;
    mp.n_gpu_layers = -1;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    mp.load_mtp = s.drafts();
    mp.no_alloc = dry;
    if (dry) mp.load_mode = LLAMA_LOAD_MODE_NONE;
    std::vector<std::string> patterns;
    std::vector<llama_model_tensor_buft_override> overrides;
    for (int32_t i = 0; i < s.cpu_layers; ++i) patterns.push_back(std::format("blk\\.{}\\.ffn_(up|down|gate|gate_up)_(ch|)exps", i));
    for (const std::string& p : patterns) overrides.push_back({p.c_str(), ggml_backend_cpu_buffer_type()});
    overrides.push_back({nullptr, nullptr});
    if (s.cpu_layers > 0) mp.tensor_buft_overrides = overrides.data();

    std::vector<std::string> names;
    std::vector<const char*> paths;
    for (const auto& part : s.files.parts) names.push_back(model::text_of(part));
    for (const std::string& n : names) paths.push_back(n.c_str());
    l->model.reset(llama_model_load_from_splits(paths.data(), paths.size(), mp));
    if (!l->model) return fail(Fault::busy, "the weights could not be loaded: the server's log says why");
    l->vocab = llama_vocab_n_tokens(llama_model_get_vocab(l->model.get()));
    l->width = llama_model_n_embd_out(l->model.get());

    llama_context_params cp = context_params(s, threads);
    cp.n_rs_seq = static_cast<uint32_t>(s.longest_draft());
    const uint32_t per_slot = cp.n_rs_seq + 1;
    cp.n_outputs_max_per_seq = std::min(per_slot, cp.n_batch);
    cp.n_outputs_max = std::min(per_slot * cp.n_seq_max, cp.n_batch);
    l->target.reset(llama_init_from_model(l->model.get(), cp));
    if (!l->target) return fail(Fault::busy, "there is no room for the conversations: use a smaller --context");
    l->batch.reset(llama_batch_ext_init(l->target.get()));
    l->rows = static_cast<int32_t>(llama_n_batch(l->target.get()));

    if (s.drafts()) {
        cp = context_params(s, threads);
        cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cp.n_batch += cp.n_seq_max;   // behind a part of a prompt comes the first token of the reply
        cp.n_ubatch = static_cast<uint32_t>(std::min(s.draft_step, s.step));
        cp.n_rs_seq = 0;
        cp.ctx_other = l->target.get();
        cp.n_outputs_max_per_seq = 1, cp.n_outputs_max = cp.n_seq_max;
        // The best token is found on the GPU: only it comes back, not the vocabulary.
        std::vector<llama_sampler_seq_config> samplers;
        for (int32_t slot = 0; slot < s.slots; ++slot) {
            llama_sampler* chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
            llama_sampler_chain_add(chain, llama_sampler_init_top_k(1));
            l->first_choice.emplace_back(chain);
            samplers.push_back({slot, chain});
        }
        cp.samplers = samplers.data(), cp.n_samplers = samplers.size();
        l->draft.reset(llama_init_from_model(l->model.get(), cp));
        if (!l->draft) return fail(Fault::busy, "there is no room for the draft layer: use a smaller --context");
        l->draft_batch.reset(llama_batch_ext_init(l->draft.get()));
        // The draft layer reads the model's hidden states where the model has left them, in the GPU's memory.
        llama_set_embeddings_nextn(l->target.get(), true, false);
        llama_set_embeddings_nextn(l->draft.get(), true, true);
        if (!llama_set_embeddings_nextn_dev(l->target.get(), true) ||
            !llama_set_ctx_state_src(l->draft.get(), l->target.get()))
            return fail(Fault::broken, "the draft layer cannot read the model's hidden states on this GPU: start with --draft 0");
    }

    ggml_threadpool_params tp = ggml_threadpool_params_default(threads);
    tp.poll = 0;   // a thread without work sleeps
    l->threads.reset(ggml_threadpool_new(&tp));
    if (!l->threads) return fail(Fault::busy, "the processor's threads could not be started");
    for (llama_context* c : {l->target.get(), l->draft.get()})
        if (c) llama_attach_threadpool(c, l->threads.get(), l->threads.get());
    return l;
}

}  // namespace qwen4_amd
