# The graphics card: what it is, how full its memory is, and Vulkan on it. Linux only.
add_library(qwen4_amd_gpu STATIC gpu.cpp gpu.h)
target_link_libraries(qwen4_amd_gpu PUBLIC nib_api ggml)

# Vulkan's library, loaded at run time. ggml links it too, so it is a library of its own.
add_library(qwen4_amd_vulkan STATIC vulkan.cpp vulkan.h)
target_include_directories(qwen4_amd_vulkan PRIVATE ${Vulkan_INCLUDE_DIRS})
target_link_libraries(qwen4_amd_vulkan PRIVATE ${CMAKE_DL_LIBS})
target_link_libraries(qwen4_amd_gpu PRIVATE qwen4_amd_vulkan)
