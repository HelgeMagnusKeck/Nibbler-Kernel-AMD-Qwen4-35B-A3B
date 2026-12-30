# The picture encoder, on the card or the processor.
add_library(qwen4_amd_vision STATIC encoder.cpp encoder.h)
target_link_libraries(qwen4_amd_vision PUBLIC qwen4_amd_engine qwen4_amd_media mtmd)
