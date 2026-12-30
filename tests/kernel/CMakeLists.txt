# What faces the server (kernel/), as a library: the test sees the classes behind the kernel file's one function.
add_library(qwen4_amd_kernel_parts STATIC ../../kernel/kernel.cpp ../../kernel/settings.cpp ../../kernel/front.cpp
            ../../kernel/pictures.cpp ../../kernel/engine.cpp)
target_link_libraries(qwen4_amd_kernel_parts PUBLIC qwen4_amd_vision qwen4_amd_chat nib_json nib_kernel)

# kernel_tests: without a GPU; needs the model's files.
add_executable(qwen4_amd_kernel_tests kernel_tests.cpp)
target_link_libraries(qwen4_amd_kernel_tests PRIVATE qwen4_amd_kernel_parts)

# engine_tests: the finished kernel file through the server's loader. GPU.
add_executable(qwen4_amd_engine_tests engine_tests.cpp loaded.h)
target_link_libraries(qwen4_amd_engine_tests PRIVATE nib_models nib_json qwen4_amd_text qwen4_amd_model)
target_compile_definitions(qwen4_amd_engine_tests PRIVATE QWEN4_AMD_KERNEL="$<TARGET_FILE:kernel_qwen4_amd>")
add_dependencies(qwen4_amd_engine_tests kernel_qwen4_amd)
