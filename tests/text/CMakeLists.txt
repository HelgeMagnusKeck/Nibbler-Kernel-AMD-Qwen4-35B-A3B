# text_tests: the tokenizer against recorded token ids (tests/golden) and the reference tokenizer's golden file
# (golden.bin, written by make_golden.py), round trips, the UTF-8 stream, random bytes and speed.
add_executable(qwen4_amd_text_tests
    text_tests.cpp
    engine_goldens.cpp
    reference_goldens.cpp
    properties.cpp
    speed.cpp
    check.h
    mini_json.h
)
target_link_libraries(qwen4_amd_text_tests PRIVATE qwen4_amd_text qwen4_amd_model)
target_compile_definitions(qwen4_amd_text_tests PRIVATE QWEN4_AMD_REPO_DIR="${QWEN4_AMD_DIR}")
