# The Qwen4-35B-A3B kernel for AMD graphics cards, on Vulkan. Built as part of Nibbler, from kernels/<this folder>
# (its docs/write-a-kernel.md). Every folder is a library; #include paths start here.
#
# It needs Vulkan's headers, the shader compiler glslc and the SPIR-V headers: the Vulkan SDK has all of them (the
# environment variable VULKAN_SDK names its folder), on Linux also the packages libvulkan-dev, glslc and spirv-headers.
#
# The tests are not part of the default build: the target qwen4_amd_tests builds them all.
set(QWEN4_AMD_DIR ${CMAKE_CURRENT_SOURCE_DIR})
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")   # gpu/ reads the Linux driver's files
    if(NOT NIBBLER_KERNELS STREQUAL "all")
        message(FATAL_ERROR "the kernel qwen4_amd runs on Linux only")
    endif()
    return()
endif()
if(DEFINED ENV{VULKAN_SDK})
    list(APPEND CMAKE_PREFIX_PATH $ENV{VULKAN_SDK})
    find_library(Vulkan_LIBRARY NAMES vulkan vulkan-1    # newer SDKs for Linux keep the loader in a folder of its own
                 HINTS $ENV{VULKAN_SDK}/lib $ENV{VULKAN_SDK}/lib/VulkanLoader/lib)
endif()
enable_language(C)
# What links Vulkan gets gpu/vulkan.cpp instead, which loads the driver's library at run time.
add_library(Vulkan::Vulkan INTERFACE IMPORTED)
find_package(Vulkan COMPONENTS glslc QUIET)
find_package(SPIRV-Headers CONFIG QUIET)
if(NOT Vulkan_FOUND OR NOT Vulkan_glslc_FOUND OR NOT SPIRV-Headers_FOUND)
    if(NOT NIBBLER_KERNELS STREQUAL "all")
        message(FATAL_ERROR "the kernel qwen4_amd needs the Vulkan SDK: set VULKAN_SDK to its folder")
    endif()
    message(STATUS "without the Vulkan SDK the kernel qwen4_amd is left out")
    return()
endif()

target_include_directories(Vulkan::Vulkan INTERFACE ${Vulkan_INCLUDE_DIRS})
target_link_libraries(Vulkan::Vulkan INTERFACE qwen4_amd_vulkan)

add_subdirectory(third_party)
include_directories(BEFORE ${QWEN4_AMD_DIR})
foreach(part text chat media model gpu engine vision)
    add_subdirectory(${part})
endforeach()

# The version in the server's status; asked again after every commit.
execute_process(COMMAND git -C ${QWEN4_AMD_DIR} rev-parse --short=12 HEAD
                OUTPUT_VARIABLE commit OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE failed)
if(failed)
    set(commit "unknown")
else()
    execute_process(COMMAND git -C ${QWEN4_AMD_DIR} rev-parse --path-format=absolute --git-path logs/HEAD
                    OUTPUT_VARIABLE log OUTPUT_STRIP_TRAILING_WHITESPACE)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${log})
endif()
nibbler_kernel(qwen4_amd
    SOURCES kernel/kernel.cpp kernel/settings.cpp kernel/settings.h kernel/front.cpp kernel/front.h kernel/pictures.cpp
            kernel/pictures.h kernel/engine.cpp kernel/engine.h kernel/version.h
    LIBRARIES qwen4_amd_vision qwen4_amd_chat nib_json)
target_compile_definitions(kernel_qwen4_amd PRIVATE QWEN4_AMD_COMMIT="${commit}")

set(tests "")
foreach(part text chat engine kernel)
    add_subdirectory(tests/${part} EXCLUDE_FROM_ALL)
    get_property(found DIRECTORY tests/${part} PROPERTY BUILDSYSTEM_TARGETS)
    list(APPEND tests ${found})
endforeach()
add_custom_target(qwen4_amd_tests DEPENDS ${tests})
