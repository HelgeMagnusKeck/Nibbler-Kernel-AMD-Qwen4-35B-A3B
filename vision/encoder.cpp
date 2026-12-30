// encoder.cpp - llama.cpp's mtmd behind encoder.h.
#include "vision/encoder.h"

#include <exception>
#include <string_view>

#include "engine/loaded.h"
#include "mtmd.h"

namespace qwen4_amd::vision {

Result<std::unique_ptr<Encoder>> Encoder::open(const Settings& s, const llama_model* model, ggml_backend_dev_t device) {
    mtmd_context_params p = mtmd_context_params_default();
    p.use_gpu = s.pictures == Pictures::gpu;
    if (p.use_gpu) p.device = device;
    p.print_timings = false;
    p.n_threads = threads_of(s);
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    p.warmup = true;
    // The plan has chosen the size already; these limits only must not get in its way.
    constexpr int kPerToken = media::kFactor * media::kFactor;
    p.image_min_tokens = static_cast<int>(media::kImageMinPixels / kPerToken);
    p.image_max_tokens = static_cast<int>(s.max_pixels / kPerToken);
    std::unique_ptr<Encoder> e(new Encoder);
    e->on_card_ = p.use_gpu;
    try {
        e->context_ = mtmd_init_from_file(model::text_of(s.files.pictures).c_str(), model, p);
    } catch (const std::exception& x) {
        return fail(Fault::busy, "the picture encoder did not start: {}", x.what());
    }
    if (!e->context_) return fail(Fault::busy, "the picture encoder did not start (--vision cpu or --vision off needs less of the card)");
    if (!mtmd_support_vision(e->context_)) return fail("{} is no picture encoder", model::text_of(s.files.pictures.filename()));
    return e;
}

Encoder::~Encoder() { mtmd_free(context_); }

Result<std::vector<float>> Encoder::encode(const std::vector<uint8_t>& rgb, const media::Plan& plan) {
    mtmd::bitmap picture(static_cast<uint32_t>(plan.size.width), static_cast<uint32_t>(plan.size.height), rgb.data());
    const mtmd_bitmap* pictures[] = {picture.ptr.get()};
    const std::string_view marker = mtmd_get_marker(context_);
    const mtmd_input_text text{.text = marker.data(), .text_len = marker.size(), .add_special = false, .parse_special = true};
    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    try {
        if (const int32_t r = mtmd_tokenize(context_, chunks.ptr.get(), &text, pictures, 1); r != 0)
            return fail(Fault::broken, "the picture encoder refused a picture (code {})", r);
        for (size_t i = 0; i < chunks.size(); ++i) {
            const mtmd_input_chunk* chunk = chunks[i];
            if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
            const size_t tokens = mtmd_input_chunk_get_n_tokens(chunk);
            if (tokens != static_cast<size_t>(plan.tokens()))
                return fail(Fault::broken, "the picture encoder makes {} tokens of a picture that has {}", tokens, plan.tokens());
            if (const int32_t r = mtmd_encode_chunk(context_, chunk); r != 0)
                return fail(Fault::broken, "the picture encoder failed (code {})", r);
            const float* rows = mtmd_get_output_embd(context_);
            return std::vector<float>(rows, rows + tokens * kRowWidth);
        }
    } catch (const std::exception& e) {
        return fail(Fault::broken, "the picture encoder failed: {}", e.what());
    }
    return fail(Fault::broken, "the picture encoder found no picture");
}

}  // namespace qwen4_amd::vision
