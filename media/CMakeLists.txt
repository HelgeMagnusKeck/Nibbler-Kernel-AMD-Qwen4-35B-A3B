# From a decoded picture to the vision tower's input: the size and the resize. CPU only.
add_library(qwen4_amd_media STATIC
    plan.cpp
    resize.cpp
    media.h
    internal.h
)
target_link_libraries(qwen4_amd_media PUBLIC nib_api)
