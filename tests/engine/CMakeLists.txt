# parts_tests: the engine's parts that need neither a GPU nor a model.
add_executable(qwen4_amd_parts_tests parts_tests.cpp check.h)
target_link_libraries(qwen4_amd_parts_tests PRIVATE qwen4_amd_engine)

# sizes: the memory a start plans for, held against what llama.cpp says it would take, without taking it.
add_executable(qwen4_amd_sizes sizes.cpp)
target_include_directories(qwen4_amd_sizes PRIVATE ${QWEN4_AMD_DIR}/third_party/llama.cpp)
target_link_libraries(qwen4_amd_sizes PRIVATE qwen4_amd_engine qwen4_amd_text)

# pieces: what the parts of a round cost. A tool, no test. GPU.
add_executable(qwen4_amd_pieces pieces.cpp)
target_link_libraries(qwen4_amd_pieces PRIVATE qwen4_amd_engine qwen4_amd_text)

# passes: how much the scores depend on the number of tokens in a pass. A tool, no test. GPU.
add_executable(qwen4_amd_passes passes.cpp)
target_link_libraries(qwen4_amd_passes PRIVATE qwen4_amd_engine qwen4_amd_text)
