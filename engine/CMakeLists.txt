# The engine: the loaded model, choosing tokens, drafts, the conversations, and the thread that runs the rounds.
add_library(qwen4_amd_engine STATIC loaded.cpp loaded.h places.cpp places.h lookup.cpp lookup.h drafts.cpp drafts.h
    sampler.cpp sampler.h reply.cpp reply.h conversations.cpp conversations.h engine.cpp engine.h memory.cpp memory.h settings.h)
target_link_libraries(qwen4_amd_engine PUBLIC nib_api qwen4_amd_model qwen4_amd_chat qwen4_amd_gpu llama ggml)
