# llama.cpp as it is, built the way its authors build it: without this project's compiler options (it needs run-time
# types, and has warnings), as static libraries, with only the Vulkan backend and the processor's.
# tools/update_llama.sh brings another version.
foreach(property COMPILE_OPTIONS COMPILE_DEFINITIONS INCLUDE_DIRECTORIES)
    set_property(DIRECTORY PROPERTY ${property} "")
endforeach()
# Its messages name their source files: from the root of the tree on, not with the folders of a computer.
add_compile_options(-ffile-prefix-map=${CMAKE_SOURCE_DIR}/=)
set(CMAKE_CXX_EXTENSIONS ON)
set(BUILD_SHARED_LIBS OFF)
set(LLAMA_BUILD_COMMON OFF)
set(LLAMA_BUILD_MTMD ON)
set(LLAMA_SUBPROCESS OFF)
set(LLAMA_ALL_WARNINGS OFF)
set(MTMD_VIDEO OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN ON CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)      # a library people would have to install; the engine brings its own threads
set(GGML_LLAMAFILE OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
if(NIBBLER_X64)                               # the cores the server is built for
    foreach(feature SSE42 AVX AVX2 BMI2 FMA F16C)
        set(GGML_${feature} ON CACHE BOOL "" FORCE)
    endforeach()
endif()
add_subdirectory(llama.cpp EXCLUDE_FROM_ALL)
