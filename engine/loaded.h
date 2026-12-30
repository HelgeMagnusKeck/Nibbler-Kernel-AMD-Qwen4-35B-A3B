// loaded.h - the model in the GPU's memory: the weights, the context that writes, the context of the draft layer, and the
// processor's threads for what the GPU does not do. It goes away as a whole. Used by one thread.
#pragma once

#include <memory>
#include <string>

#include "engine/settings.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"
#include "names.h"

namespace qwen4_amd {

template <auto free>
struct Free {
    template <class T>
    void operator()(T* p) const { free(p); }
};
using ModelPtr = std::unique_ptr<llama_model, Free<llama_model_free>>;
using ContextPtr = std::unique_ptr<llama_context, Free<llama_free>>;
using BatchPtr = std::unique_ptr<llama_batch_ext, Free<llama_batch_ext_free>>;
using SamplerPtr = std::unique_ptr<llama_sampler, Free<llama_sampler_free>>;
using ThreadsPtr = std::unique_ptr<ggml_threadpool, Free<ggml_threadpool_free>>;

struct Loaded {
    ThreadsPtr threads;                       // the contexts use them, so they go last
    ModelPtr model;
    std::vector<SamplerPtr> first_choice;     // per slot: the draft layer's best token, found on the GPU
    ContextPtr target;                        // the model itself
    ContextPtr draft;                         // its draft layer; null without drafts
    BatchPtr batch, draft_batch;
    int32_t vocab = 0, width = 0;             // tokens there are, values in a hidden state
    int32_t rows = 0;                         // of the state buffer: row r is token r of the last batch, rows + s is slot s's

    // Reads the weights. `device`: the GPU. A model that does not fit fails here, with a sentence.
    // `dry`: allocates nothing and reads nothing but headers, for a look at the sizes; such a model cannot run.
    static Result<std::unique_ptr<Loaded>> open(const Settings& settings, ggml_backend_dev_t device, bool dry = false);
};

ggml_type type_of(Precision precision);
// The processor's threads for what runs there: as set, else one per core.
int32_t threads_of(const Settings& settings);

}  // namespace qwen4_amd
