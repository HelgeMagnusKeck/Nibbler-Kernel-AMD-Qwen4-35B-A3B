# What the model's files say about themselves: the headers of GGUF files, and which files of a folder are the model. No
# GPU, no weights.
add_library(qwen4_amd_model STATIC gguf.cpp gguf.h files.cpp files.h)
target_link_libraries(qwen4_amd_model PUBLIC nib_api)
